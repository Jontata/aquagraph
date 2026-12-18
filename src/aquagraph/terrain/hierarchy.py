"""Build depression merge hierarchies and filter by filling-to-spill volume."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._kernels import as_heights, index_dtype
from .._kernels.grid import adjacent_label_pairs
from .._kernels.hierarchy import (
    basin_sinks,
    build_merge_tree,
    depression_storage,
    filter_by_volume,
    first_spill_edges,
    group_basins,
    group_labels,
    group_spill_levels,
    label_depressions,
    map_pools,
)
from .._kernels.drainage import flow_directions
from .._kernels.rendering import depth_grid
from .catchments import _map_downhill


@dataclass(frozen=True)
class DepressionHierarchy:
    """Unrounded watershed/spill graph and its ascending-flood binary merge tree.

    Basin/leaf 0 is the outside outlet at -infinity. Internal tree nodes start
    after the leaves. Same-height merges are simultaneous flood events represented
    in deterministic binary order, not additional retained depressions.
    Index arrays are int32 below 2**31 cells; float32 elevation stays float32.
    """

    elevation: NDArray[np.float32] | NDArray[np.float64]
    basin_labels: NDArray[np.int32] | NDArray[np.int64]
    basin_sinks: NDArray[np.int32] | NDArray[np.int64]
    basin_floor_m: NDArray[np.float64]
    edge_basins: NDArray[np.int32] | NDArray[np.int64]
    edge_spill_m: NDArray[np.float64]
    node_children: NDArray[np.int32] | NDArray[np.int64]
    node_parent: NDArray[np.int32] | NDArray[np.int64]
    node_merge_m: NDArray[np.float64]
    node_spill_m: NDArray[np.float64]
    node_floor_m: NDArray[np.float64]
    flow_directions: NDArray[np.uint8] | None = None
    edge_cells: NDArray[np.int32] | NDArray[np.int64] | None = None


@dataclass(frozen=True)
class VolumeDepressionMapping:
    """Volume-qualified depression/catchment IDs; 0 means no retained group.

    Spill/floor/sink/storage vectors are indexed by group ID; 0 is unused.
    Depths describe separate filling-to-spill states, not one rainfall event.
    """

    catchment_labels: NDArray[np.uint16] | NDArray[np.uint32]
    depression_labels: NDArray[np.uint16] | NDArray[np.uint32]
    depth_at_spill_m: NDArray[np.float32] | NDArray[np.float16]
    spill_elevation_m: NDArray[np.float64]
    floor_elevation_m: NDArray[np.float64]
    sink_indices: NDArray[np.int32] | NDArray[np.int64]
    storage_volume_m3: NDArray[np.float64]


@dataclass(frozen=True)
class RetainedGroups:
    """The groups after the volume filter: each cell's group, and vectors indexed like the mapping's."""

    catchment_labels: NDArray[np.uint16] | NDArray[np.uint32]
    sink_indices: NDArray[np.int32] | NDArray[np.int64]
    floor_elevation_m: NDArray[np.float64]
    spill_elevation_m: NDArray[np.float64]
    basin_spill_cells: NDArray[np.int32] | NDArray[np.int64] | None = None


def build_depression_hierarchy(
    elevation: ArrayLike, *, open_boundary_mask: NDArray[np.bool_] | None = None, keep_drainage: bool = False,
) -> DepressionHierarchy:
    """Flood unrounded basins through ascending saddles with an open outer edge.

    The minimum saddle graph of downhill catchments preserves the raster's
    sublevel-set connectivity, allowing union-find flooding at basin rather than
    individual-pixel scale. NoData is a barrier, not an invented elevation.
    Edges are ordered by (spill, lower basin, higher basin).
    keep_drainage also keeps one-byte flow directions (1 B/cell) and each
    edge's (low, high) crossing cells, from which retain_groups finds where
    absorbed basins spill.
    """
    heights = np.ascontiguousarray(as_heights(elevation))
    base = _map_downhill(heights, open_boundary_mask)
    flow_to, sink_indices, labels = base.flow_to, base.sink_indices, base.labels
    del base
    sinks = basin_sinks(sink_indices.reshape(-1), labels.reshape(-1), int(labels.max()) + 1)
    del sink_indices
    directions = None
    if keep_drainage:
        directions = np.empty(heights.shape, np.uint8)
        flow_directions(flow_to.reshape(-1), heights.shape[1], directions.reshape(-1))
    del flow_to
    flat_heights = heights.reshape(-1)
    floors = np.full(sinks.size, -np.inf)
    floors[1:] = flat_heights[sinks[1:]]
    lows, highs, edge_spill, low_cells, high_cells = adjacent_label_pairs(
        flat_heights, labels.reshape(-1), heights.shape[1], sinks.size,
    )
    edge_basins = np.column_stack((lows, highs))
    edge_cells = None
    if keep_drainage:
        edge_cells = np.empty((low_cells.size, 2), index_dtype(heights.size))
        edge_cells[:, 0], edge_cells[:, 1] = low_cells, high_cells
    del low_cells, high_cells

    size = 2 * sinks.size - 1
    children = np.full((size, 2), -1, dtype=index_dtype(size))
    node_parent = np.full(size, -1, dtype=index_dtype(size))
    merge_m, spill_m, node_floor = (np.full(size, np.nan) for _ in range(3))
    merge_m[:sinks.size] = node_floor[:sinks.size] = floors
    merges = build_merge_tree(edge_basins, edge_spill, children, node_parent, merge_m, spill_m, node_floor)
    if merges < sinks.size - 1:
        raise ValueError("A valid elevation component has no path to the open outer boundary.")
    return DepressionHierarchy(
        heights, labels, sinks, floors, edge_basins, edge_spill,
        children, node_parent, merge_m, spill_m, node_floor, directions, edge_cells,
    )


def map_volume_depressions(
    hierarchy: DepressionHierarchy, *, minimum_volume_m3: float, pixel_area_m2: float,
    depth_dtype: type[np.floating] = np.float32,
) -> VolumeDepressionMapping:
    """Retain basins storing at least x m3 at their first remaining spill.

    Activate pixels below each ascending saddle, maintaining submerged cell
    counts and elevation sums per union-find component. A small-volume basin
    joins a qualified neighbor; if both are small, retain their deepest bottom.
    Never replace a qualified bottom with a deeper but disconnected small pit.
    Depths are float64 values rounded once to depth_dtype (float32 or float16).

    Two shortcuts are exact in real arithmetic and could differ from re-testing
    every edge only at a float-rounding tie with the threshold: cells at or above
    the level where their basin's component first contains the outside are not
    activated (every group there is then qualified or the outside), and a
    qualified root stays qualified.
    """
    groups = retain_groups(
        hierarchy, minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2,
    )
    return map_group_cells(
        hierarchy.elevation, groups,
        minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2, depth_dtype=depth_dtype,
    )


def retain_groups(
    hierarchy: DepressionHierarchy, *, minimum_volume_m3: float, pixel_area_m2: float,
) -> RetainedGroups:
    """The volume filter of map_volume_depressions.

    With the hierarchy's edge cells, basin_spill_cells holds, per absorbed basin,
    the cell across the saddle where it spills (-1 for each group's own basin).
    """
    if not np.isfinite(minimum_volume_m3) or minimum_volume_m3 <= 0:
        raise ValueError("minimum_volume_m3 must be finite and positive.")
    if not np.isfinite(pixel_area_m2) or pixel_area_m2 <= 0:
        raise ValueError("pixel_area_m2 must be finite and positive.")
    edge_cells = hierarchy.edge_cells
    if edge_cells is None:
        edge_cells = np.empty((0, 2), hierarchy.basin_sinks.dtype)
        spill_cells = np.empty(0, hierarchy.basin_sinks.dtype)
    else:
        spill_cells = np.full(hierarchy.basin_sinks.size, -1, edge_cells.dtype)
    parent = filter_by_volume(
        hierarchy.elevation.reshape(-1), hierarchy.basin_labels.reshape(-1),
        hierarchy.node_parent, hierarchy.node_merge_m, hierarchy.edge_basins,
        hierarchy.edge_spill_m, hierarchy.basin_floor_m,
        float(minimum_volume_m3), float(pixel_area_m2), edge_cells, spill_cells,
    )
    basin_group, group_sinks, group_floors = group_basins(
        parent, hierarchy.basin_sinks, hierarchy.basin_floor_m,
    )
    spill = group_spill_levels(hierarchy.edge_basins, hierarchy.edge_spill_m, basin_group, group_sinks.size)
    if group_sinks.size - 1 > np.iinfo(np.uint32).max:
        raise ValueError("Watershed labels must fit in uint32.")
    label_dtype = np.uint16 if group_sinks.size - 1 <= np.iinfo(np.uint16).max else np.uint32
    catchments = np.empty(hierarchy.basin_labels.shape, label_dtype)
    group_labels(hierarchy.basin_labels.reshape(-1), basin_group, catchments.reshape(-1))
    return RetainedGroups(
        catchments, group_sinks, group_floors, spill,
        spill_cells if hierarchy.edge_cells is not None else None,
    )


def map_group_cells(
    heights: NDArray[np.float32] | NDArray[np.float64], groups: RetainedGroups,
    *, minimum_volume_m3: float, pixel_area_m2: float, depth_dtype: type[np.floating],
) -> VolumeDepressionMapping:
    """Depressions, depths and storage of the retained groups."""
    flat_heights, catchments = heights.reshape(-1), groups.catchment_labels.reshape(-1)
    spill = groups.spill_elevation_m
    pool_offsets, pool_cells = map_pools(
        flat_heights, heights.shape[1], catchments, groups.sink_indices, spill,
    )
    depressions = label_depressions(
        flat_heights, catchments, pool_offsets, pool_cells, groups.sink_indices, spill,
    ).reshape(heights.shape)
    del pool_offsets, pool_cells
    storage = depression_storage(flat_heights, depressions.reshape(-1), spill, float(pixel_area_m2))
    if not np.all(storage[1:] >= minimum_volume_m3):
        raise RuntimeError("Retained basin does not meet the minimum volume at its spill.")
    return VolumeDepressionMapping(
        groups.catchment_labels, depressions, depth_grid(heights, depressions, spill, depth_dtype),
        spill, groups.floor_elevation_m, groups.sink_indices, storage,
    )


def find_spill_edges(
    hierarchy: DepressionHierarchy, mapping: VolumeDepressionMapping,
) -> NDArray[np.int64]:
    """Return (last inside pixel, first outside pixel), indexed by group ID.

    Follow the retained bottom's connected pool through cells at or below its
    spill level, including dry saddle cells. Choose the lexicographically first
    source/target pair when multiple boundary edges spill at the same level.
    Index 0 is unused; pixel indices are flattened in C order.
    """
    return find_group_spill_edges(hierarchy.elevation, mapping)


def find_group_spill_edges(
    heights: NDArray[np.float32] | NDArray[np.float64], mapping: VolumeDepressionMapping,
) -> NDArray[np.int64]:
    """find_spill_edges from the heights alone."""
    edges = np.full((mapping.sink_indices.size, 2), -1, dtype=np.int64)
    flat_heights = heights.reshape(-1)
    catchments = mapping.catchment_labels.reshape(-1)
    width = heights.shape[1]
    pool_offsets, pool_cells = map_pools(
        flat_heights, width, catchments, mapping.sink_indices, mapping.spill_elevation_m,
    )
    missing = first_spill_edges(
        flat_heights, width, catchments, pool_offsets, pool_cells, mapping.spill_elevation_m, edges,
    )
    if missing:
        raise RuntimeError(f"No reachable spill edge for retained group {missing}.")
    return edges
