"""Build depression merge hierarchies and filter by filling-to-spill volume."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .catchments import _map_downhill


@dataclass(frozen=True)
class DepressionHierarchy:
    """Unrounded catchment/spill graph and its ascending-flood binary merge tree.

    Basin/leaf 0 is the outside outlet at -infinity. Internal tree nodes start
    after the leaves. Same-height merges are simultaneous flood events represented
    in deterministic binary order, not additional retained depressions.
    """

    elevation: NDArray[np.float64]
    basin_labels: NDArray[np.int64]
    basin_sinks: NDArray[np.int64]
    basin_sink_m: NDArray[np.float64]
    edge_basins: NDArray[np.int64]
    edge_spill_m: NDArray[np.float64]
    node_children: NDArray[np.int64]
    node_parent: NDArray[np.int64]
    node_merge_m: NDArray[np.float64]
    node_spill_m: NDArray[np.float64]
    node_sink_m: NDArray[np.float64]


@dataclass(frozen=True)
class VolumeDepressionMapping:
    """Volume-qualified depression/catchment IDs; 0 means no retained depression.

    Spill-level, sink and capacity vectors are indexed by catchment ID; 0 is unused.
    Depths describe separate filling-to-spill states, not one rainfall event.
    """

    catchment_labels: NDArray[np.int64]
    depression_labels: NDArray[np.int64]
    depth_at_spill_m: NDArray[np.float64]
    spill_level_m: NDArray[np.float64]
    sink_elevation_m: NDArray[np.float64]
    sink_cells: NDArray[np.int64]
    depression_capacity_m3: NDArray[np.float64]


def _find_root(parent: NDArray[np.int64], index: int) -> int:
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = int(parent[index])
    return index


def build_depression_hierarchy(
    elevation: ArrayLike, *, open_boundary_mask: NDArray[np.bool_] | None = None,
) -> DepressionHierarchy:
    """Flood unrounded basins through ascending saddles with an open outer edge.

    The minimum saddle graph of downhill catchments preserves the raster's
    sublevel-set connectivity, allowing union-find flooding at basin rather than
    individual-pixel scale. NoData is a barrier, not an invented elevation.
    """
    heights = np.ma.asarray(elevation, dtype=np.float64).filled(np.nan)
    base = _map_downhill(heights, open_boundary_mask)
    valid = np.isfinite(heights)
    labels = base.basin_labels
    sinks = np.concatenate((
        np.array([-1], dtype=np.int64),
        np.unique(base.cell_sinks[labels > 0]),
    ))
    del base
    sinks_m = np.full(sinks.size, -np.inf, dtype=np.float64)
    sinks_m[1:] = heights.ravel()[sinks[1:]]
    height, width = heights.shape
    pair_dtype = np.int32 if sinks.size - 1 <= np.iinfo(np.int32).max else np.int64
    pairs = []
    saddles = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        source = (slice(0, height - dy), slice(max(0, -dx), min(width, width - dx)))
        target = (slice(dy, height), slice(max(0, dx), min(width, width + dx)))
        different = valid[source] & valid[target] & (labels[source] != labels[target])
        a = labels[source][different].astype(pair_dtype, copy=False)
        b = labels[target][different].astype(pair_dtype, copy=False)
        pairs.append(np.column_stack((np.minimum(a, b), np.maximum(a, b))))
        saddles.append(np.maximum(heights[source][different], heights[target][different]))
    del a, b, different, valid
    edge_basins = np.concatenate(pairs)
    del pairs
    edge_spill = np.concatenate(saddles)
    del saddles
    if edge_spill.size:
        keys = np.multiply(edge_basins[:, 0], sinks.size, dtype=np.int64)
        keys += edge_basins[:, 1]
        order = np.lexsort((edge_spill, keys))
        ordered_keys = keys[order]
        del keys
        first = np.concatenate(([True], ordered_keys[1:] != ordered_keys[:-1]))
        del ordered_keys
        order = order[first]
        del first
        edge_basins, edge_spill = edge_basins[order], edge_spill[order]
        order = np.argsort(edge_spill, kind="stable")
        edge_basins, edge_spill = edge_basins[order], edge_spill[order]
    edge_basins = edge_basins.astype(np.int64, copy=False)

    size = 2 * sinks.size - 1
    children = np.full((size, 2), -1, dtype=np.int64)
    node_parent = np.full(size, -1, dtype=np.int64)
    merge_m = np.full(size, np.nan, dtype=np.float64)
    spill_m = np.full(size, np.nan, dtype=np.float64)
    node_sink = np.full(size, np.nan, dtype=np.float64)
    merge_m[:sinks.size] = sinks_m
    node_sink[:sinks.size] = sinks_m
    parent = np.arange(sinks.size, dtype=np.int64)
    current_node = parent.copy()
    next_node = sinks.size
    for (a, b), saddle in zip(edge_basins, edge_spill):
        ra, rb = _find_root(parent, int(a)), _find_root(parent, int(b))
        if ra == rb:
            continue
        left, right = sorted((int(current_node[ra]), int(current_node[rb])))
        children[next_node] = (left, right)
        node_parent[[left, right]] = next_node
        spill_m[[left, right]] = saddle
        merge_m[next_node] = saddle
        node_sink[next_node] = min(node_sink[left], node_sink[right])
        parent[rb] = ra
        current_node[ra] = next_node
        next_node += 1
    outside_root = _find_root(parent, 0)
    if any(_find_root(parent, i) != outside_root for i in range(sinks.size)):
        raise ValueError("A valid elevation component has no path to the open outer boundary.")
    return DepressionHierarchy(
        heights, labels, sinks, sinks_m, edge_basins, edge_spill,
        children[:next_node], node_parent[:next_node], merge_m[:next_node],
        spill_m[:next_node], node_sink[:next_node],
    )


def map_volume_depressions(
    hierarchy: DepressionHierarchy, *, minimum_volume_m3: float, pixel_area_m2: float,
) -> VolumeDepressionMapping:
    """Retain depressions holding at least x m3 at their first remaining spill.

    Activate pixels below each ascending saddle, maintaining submerged cell
    counts and elevation sums per union-find component. A small depression
    joins a qualified neighbor; if both are small, retain their deepest sink.
    Never replace a qualified sink with a deeper but disconnected small depression.
    """
    if not np.isfinite(minimum_volume_m3) or minimum_volume_m3 <= 0:
        raise ValueError("minimum_volume_m3 must be finite and positive.")
    if not np.isfinite(pixel_area_m2) or pixel_area_m2 <= 0:
        raise ValueError("pixel_area_m2 must be finite and positive.")
    parent = np.arange(hierarchy.basin_sinks.size, dtype=np.int64)
    wet_count = np.zeros(parent.size, dtype=np.int64)
    elevation_sum = np.zeros(parent.size, dtype=np.float64)
    heights = hierarchy.elevation.ravel()
    basins = hierarchy.basin_labels.ravel()
    order = np.flatnonzero(basins > 0)
    order = order[np.argsort(heights[order], kind="stable")]
    stops = np.searchsorted(heights[order], hierarchy.edge_spill_m)
    reference = float(np.min(heights[np.isfinite(heights)]))
    position = 0
    activation_chunk_size = 65_536
    for (a, b), saddle, stop in zip(hierarchy.edge_basins, hierarchy.edge_spill_m, stops):
        for start in range(position, stop, activation_chunk_size):
            batch = slice(start, min(stop, start + activation_chunk_size))
            roots = parent[basins[order[batch]]]
            while True:
                ancestors = parent[roots]
                if np.array_equal(ancestors, roots):
                    break
                roots = ancestors
            retained = roots != 0
            roots = roots[retained]
            np.add.at(wet_count, roots, 1)
            np.add.at(elevation_sum, roots, heights[order[batch][retained]] - reference)
        position = stop
        ra, rb = _find_root(parent, int(a)), _find_root(parent, int(b))
        if ra == rb:
            continue
        volume_a = (
            np.inf if ra == 0 else
            ((saddle - reference) * wet_count[ra] - elevation_sum[ra]) * pixel_area_m2
        )
        volume_b = (
            np.inf if rb == 0 else
            ((saddle - reference) * wet_count[rb] - elevation_sum[rb]) * pixel_area_m2
        )
        qualifies_a = volume_a >= minimum_volume_m3
        qualifies_b = volume_b >= minimum_volume_m3
        if qualifies_a and qualifies_b:
            continue
        if qualifies_a:
            survivor, absorbed = ra, rb
        elif qualifies_b:
            survivor, absorbed = rb, ra
        elif (hierarchy.basin_sink_m[ra], ra) <= (hierarchy.basin_sink_m[rb], rb):
            survivor, absorbed = ra, rb
        else:
            survivor, absorbed = rb, ra
        parent[absorbed] = survivor
        wet_count[survivor] += wet_count[absorbed]
        elevation_sum[survivor] += elevation_sum[absorbed]

    del order
    result = _map_retained_depressions(hierarchy, parent, pixel_area_m2=pixel_area_m2)
    if not np.all(result.depression_capacity_m3[1:] >= minimum_volume_m3):
        raise RuntimeError("Retained depression does not meet the minimum volume at its spill.")
    return result


def _map_retained_depressions(
    hierarchy: DepressionHierarchy, parent: NDArray[np.int64], *,
    pixel_area_m2: float,
) -> VolumeDepressionMapping:
    sinks_m = hierarchy.basin_sink_m
    roots = np.array([_find_root(parent, i) for i in range(parent.size)], dtype=np.int64)
    retained = np.unique(roots[roots != 0])
    retained = retained[np.argsort(hierarchy.basin_sinks[retained])]
    root_to_depression = np.zeros(parent.size, dtype=np.int64)
    root_to_depression[retained] = np.arange(1, retained.size + 1)
    leaf_to_group = root_to_depression[roots]
    catchments = leaf_to_group[hierarchy.basin_labels]
    spill = np.full(retained.size + 1, np.inf, dtype=np.float64)
    group_edges = leaf_to_group[hierarchy.edge_basins]
    boundary = group_edges[:, 0] != group_edges[:, 1]
    for side in (0, 1):
        np.minimum.at(spill, group_edges[boundary, side], hierarchy.edge_spill_m[boundary])
    spill[0] = np.nan
    depression_sinks = np.concatenate((np.array([-1], dtype=np.int64), hierarchy.basin_sinks[retained]))
    depression_sink_m = np.concatenate((np.array([np.nan]), sinks_m[retained]))
    heights = hierarchy.elevation
    height, width = heights.shape
    depressions = np.zeros(heights.shape, dtype=np.int64)
    flat_labels = depressions.ravel()
    visited = np.zeros(heights.size, dtype=bool)
    flat_catchments = catchments.ravel()
    flat_heights = heights.ravel()
    for depression, sink in enumerate(depression_sinks[1:], start=1):
        queue = deque([int(sink)])
        flat_labels[sink] = depression
        visited[sink] = True
        while queue:
            current = queue.popleft()
            row, col = divmod(current, width)
            for rr in range(max(0, row - 1), min(height, row + 2)):
                for cc in range(max(0, col - 1), min(width, col + 2)):
                    neighbor = rr * width + cc
                    if (
                        not visited[neighbor]
                        and flat_catchments[neighbor] == depression
                        and flat_heights[neighbor] <= spill[depression]
                    ):
                        visited[neighbor] = True
                        if flat_heights[neighbor] < spill[depression]:
                            flat_labels[neighbor] = depression
                        queue.append(neighbor)
    depth = np.zeros(heights.shape, dtype=np.float64)
    wet = depressions > 0
    depth[wet] = spill[depressions[wet]] - heights[wet]
    depth[~np.isfinite(heights)] = np.nan
    capacity = np.bincount(
        depressions[wet], weights=depth[wet] * pixel_area_m2,
        minlength=depression_sinks.size,
    ).astype(np.float64, copy=False)
    capacity[0] = np.nan
    return VolumeDepressionMapping(
        catchments, depressions, depth, spill, depression_sink_m, depression_sinks, capacity,
    )


def find_spill_edges(
    hierarchy: DepressionHierarchy, mapping: VolumeDepressionMapping,
) -> NDArray[np.int64]:
    """Return (last inside pixel, first outside pixel), indexed by catchment ID.

    Follow the cells connected to the retained sink at or below its
    spill level, including dry saddle cells. Choose the lexicographically first
    source/target pair when multiple boundary edges spill at the same level.
    Index 0 is unused; pixel indices are flattened in C order.
    """
    heights = hierarchy.elevation.ravel()
    catchments = mapping.catchment_labels.ravel()
    height, width = hierarchy.elevation.shape
    edges = np.full((mapping.sink_cells.size, 2), -1, dtype=np.int64)
    if mapping.sink_cells.size == 1:
        return edges
    finite = np.isfinite(heights)
    visited = np.zeros(heights.size, dtype=bool)
    for depression, sink in enumerate(mapping.sink_cells[1:], start=1):
        level = mapping.spill_level_m[depression]
        queue = deque([int(sink)])
        visited[sink] = True
        best: tuple[int, int] | None = None
        while queue:
            current = queue.popleft()
            row, col = divmod(current, width)
            current_height = heights[current]
            left, right = max(0, col - 1), min(width, col + 2)
            for rr in range(max(0, row - 1), min(height, row + 2)):
                row_start = rr * width
                for neighbor in range(row_start + left, row_start + right):
                    if catchments[neighbor] == depression:
                        if visited[neighbor] or not finite[neighbor] or heights[neighbor] > level:
                            continue
                        visited[neighbor] = True
                        queue.append(neighbor)
                    elif finite[neighbor] and max(current_height, heights[neighbor]) == level:
                        candidate = (current, neighbor)
                        if best is None or candidate < best:
                            best = candidate
        if best is None:
            raise RuntimeError(f"No reachable spill edge for retained depression {depression}.")
        edges[depression] = best
    return edges
