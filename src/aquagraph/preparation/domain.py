"""Keep whole catchments and every spill/merge dependency of an area of interest."""

import logging
from dataclasses import replace
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.features import geometry_mask

from ..observations import geometries_in_grid
from ..terrain import DepressionMap

logger = logging.getLogger(__name__)


def select_domain(
    depressions: DepressionMap,
    boundaries: str | Path | gpd.GeoDataFrame,
    transform: Affine,
    crs: CRS,
    required_features: tuple[gpd.GeoDataFrame, ...] = (),
) -> DepressionMap:
    features = boundaries if isinstance(boundaries, gpd.GeoDataFrame) else gpd.read_file(boundaries)
    features = geometries_in_grid(features, crs)
    if features.empty or not features.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise ValueError("Simulation boundaries must be valid, nonempty polygons.")
    seeds = geometry_mask(
        features.geometry, out_shape=depressions.valid_mask.shape,
        transform=transform, invert=True, all_touched=True,
    )
    if not np.any(seeds & depressions.valid_mask):
        raise ValueError("Simulation boundaries contain no valid terrain cells.")
    for required in required_features:
        required = geometries_in_grid(required, crs)
        if not required.empty:
            geometries = required.geometry
            if required.geom_type.eq("LineString").all():
                geometries = geometries.boundary
            seeds |= geometry_mask(
                geometries, out_shape=seeds.shape, transform=transform,
                invert=True, all_touched=True,
            )

    graph = depressions.capacity_graph
    if graph.ground_elevation_m is None:
        raise ValueError("Domain selection requires the prepared elevation grid.")
    roots = np.zeros(len(graph.nodes) + 1, dtype=np.int64)
    incoming: dict[int, list[int]] = {}
    for node in reversed(graph.nodes):
        roots[node.node_id] = roots[node.parent_id] if node.parent_id else node.node_id
    for node in graph.nodes:
        if not node.parent_id and node.spill_target_leaf_id:
            target = int(roots[node.spill_target_leaf_id])
            incoming.setdefault(target, []).append(node.node_id)

    # A merged pond needs both siblings; a retained outlet also needs every
    # otherwise separate tree that can spill into it.
    pending = list(np.unique(roots[depressions.catchment_labels[seeds]]))
    retained_roots = np.zeros(len(roots), dtype=bool)
    while pending:
        root = pending.pop()
        if root and not retained_roots[root]:
            retained_roots[root] = True
            pending.extend(incoming.get(int(root), ()))
    retained = retained_roots[roots]
    ids = np.flatnonzero(retained)
    node_ids = np.zeros(len(roots), dtype=np.int64)
    node_ids[ids] = np.arange(1, ids.size + 1)
    leaf_count = int(np.count_nonzero(retained[1:graph.leaf_count + 1]))
    leaf_ids = node_ids[:graph.leaf_count + 1]
    labels = leaf_ids[depressions.catchment_labels].astype(depressions.catchment_labels.dtype)
    valid = depressions.valid_mask & ((labels > 0) | seeds)

    connections = []
    connection_ids = np.full(len(graph.connections), -1, dtype=np.int64)
    for index, connection in enumerate(graph.connections):
        if retained[connection.leaf_a] or retained[connection.leaf_b]:
            connection_ids[index] = len(connections)
            connections.append(replace(
                connection, leaf_a=int(leaf_ids[connection.leaf_a]),
                leaf_b=int(leaf_ids[connection.leaf_b]),
            ))
    nodes = tuple(
        replace(
            node, node_id=int(node_ids[node.node_id]), parent_id=int(node_ids[node.parent_id]),
            children=(
                int(node_ids[node.children[0]]), int(node_ids[node.children[1]]),
            ) if node.children else None,
            spill_connection_id=int(connection_ids[node.spill_connection_id]),
            spill_source_leaf_id=int(leaf_ids[node.spill_source_leaf_id]),
            spill_target_leaf_id=int(leaf_ids[node.spill_target_leaf_id]),
        )
        for node in graph.nodes if retained[node.node_id]
    )
    curve_indices = [
        np.arange(graph.curve_offsets[index - 1], graph.curve_offsets[index])
        for index in ids
    ]
    samples = np.concatenate(curve_indices) if curve_indices else np.empty(0, dtype=np.int64)
    offsets = np.cumsum([0, *(len(indices) for indices in curve_indices)], dtype=np.int64)
    ground = graph.ground_elevation_m.copy()
    ground[~valid] = np.nan
    selected_graph = replace(
        graph, nodes=nodes, connections=tuple(connections), leaf_count=leaf_count,
        curve_offsets=offsets, curve_volume_m3=graph.curve_volume_m3[samples],
        curve_level_m=graph.curve_level_m[samples], leaf_labels=labels, ground_elevation_m=ground,
    )
    logger.info(
        "AOI retains %s/%s catchments and %s/%s graph nodes, including upstream dependencies.",
        leaf_count, graph.leaf_count, len(nodes), len(graph.nodes),
    )
    return replace(
        depressions, capacity_graph=selected_graph, catchment_labels=labels,
        depression_labels=leaf_ids[depressions.depression_labels].astype(depressions.depression_labels.dtype),
        depth_at_spill_m=np.where(valid, depressions.depth_at_spill_m, np.nan),
        valid_mask=valid,
        catchments=tuple(
            replace(
                catchment, catchment_id=int(leaf_ids[catchment.catchment_id]),
                downstream_catchment_id=int(leaf_ids[catchment.downstream_catchment_id]),
            )
            for catchment in depressions.catchments if retained[catchment.catchment_id]
        ),
    )
