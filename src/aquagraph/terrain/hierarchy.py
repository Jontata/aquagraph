"""Build depression merge hierarchies and filter by filling-to-spill volume."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._kernels import as_heights, index_dtype
from .._kernels.grid import adjacent_label_pairs
from .._kernels.hierarchy import (
    basin_sinks,
    build_merge_tree,
    depression_capacity,
    filter_by_volume,
    first_spill_edges,
    assign_basins,
    label_catchments,
    depression_spill_levels,
    label_depressions,
    map_spill_level_cells,
)
from .._kernels.flow_paths import flow_directions
from .._kernels.rendering import depth_grid
from .catchments import _map_downhill


@dataclass(frozen=True)
class DepressionHierarchy:
    """Unrounded basin/spill graph and its ascending-flood binary merge tree.

    Basin/leaf 0 is the outside outlet at -infinity. Internal tree nodes start
    after the leaves. Same-height merges are simultaneous flood events represented
    in deterministic binary order, not additional retained depressions.
    Index arrays are int32 below 2**31 cells; float32 elevation stays float32.
    """

    elevation: NDArray[np.float32] | NDArray[np.float64]
    basin_labels: NDArray[np.int32] | NDArray[np.int64]
    basin_sinks: NDArray[np.int32] | NDArray[np.int64]
    basin_sink_m: NDArray[np.float64]
    edge_basins: NDArray[np.int32] | NDArray[np.int64]
    edge_spill_m: NDArray[np.float64]
    node_children: NDArray[np.int32] | NDArray[np.int64]
    node_parent: NDArray[np.int32] | NDArray[np.int64]
    node_merge_m: NDArray[np.float64]
    node_spill_m: NDArray[np.float64]
    node_sink_m: NDArray[np.float64]
    flow_directions: NDArray[np.uint8] | None = None
    edge_cells: NDArray[np.int32] | NDArray[np.int64] | None = None


@dataclass(frozen=True)
class VolumeDepressionMapping:
    """Volume-qualified depression/catchment IDs; 0 means no retained depression.

    Spill-level, sink and capacity vectors are indexed by catchment ID; 0 is unused.
    Depths describe separate filling-to-spill states, not one rainfall event.
    """

    catchment_labels: NDArray[np.uint16] | NDArray[np.uint32]
    depression_labels: NDArray[np.uint16] | NDArray[np.uint32]
    depth_at_spill_m: NDArray[np.float32] | NDArray[np.float16]
    spill_level_m: NDArray[np.float64]
    sink_elevation_m: NDArray[np.float64]
    sink_cells: NDArray[np.int32] | NDArray[np.int64]
    depression_capacity_m3: NDArray[np.float64]


@dataclass(frozen=True)
class RetainedDepressions:
    """The retained depressions after the volume filter: each cell's catchment, and vectors indexed like the mapping's."""

    catchment_labels: NDArray[np.uint16] | NDArray[np.uint32]
    sink_cells: NDArray[np.int32] | NDArray[np.int64]
    sink_elevation_m: NDArray[np.float64]
    spill_level_m: NDArray[np.float64]
    basin_spill_cells: NDArray[np.int32] | NDArray[np.int64] | None = None


def build_depression_hierarchy(
    elevation: ArrayLike, *, open_boundary_mask: NDArray[np.bool_] | None = None, keep_flow_paths: bool = False,
) -> DepressionHierarchy:
    """Flood unrounded basins through ascending saddles with an open outer edge.

    The minimum saddle graph of downhill basins preserves the raster's
    sublevel-set connectivity, allowing union-find flooding at basin rather than
    individual-pixel scale. NoData is a barrier, not an invented elevation.
    Edges are ordered by (spill, lower basin, higher basin).
    keep_flow_paths also keeps one-byte flow directions (1 B/cell) and each
    edge's (low, high) crossing cells, from which retain_depressions finds where
    absorbed basins spill.
    """
    heights = np.ascontiguousarray(as_heights(elevation))
    base = _map_downhill(heights, open_boundary_mask)
    flow_to, cell_sinks, labels = base.flow_to, base.cell_sinks, base.basin_labels
    del base
    sinks = basin_sinks(cell_sinks.reshape(-1), labels.reshape(-1), int(labels.max()) + 1)
    del cell_sinks
    directions = None
    if keep_flow_paths:
        directions = np.empty(heights.shape, np.uint8)
        flow_directions(flow_to.reshape(-1), heights.shape[1], directions.reshape(-1))
    del flow_to
    flat_heights = heights.reshape(-1)
    sinks_m = np.full(sinks.size, -np.inf)
    sinks_m[1:] = flat_heights[sinks[1:]]
    lows, highs, edge_spill, low_cells, high_cells = adjacent_label_pairs(
        flat_heights, labels.reshape(-1), heights.shape[1], sinks.size,
    )
    edge_basins = np.column_stack((lows, highs))
    edge_cells = None
    if keep_flow_paths:
        edge_cells = np.empty((low_cells.size, 2), index_dtype(heights.size))
        edge_cells[:, 0], edge_cells[:, 1] = low_cells, high_cells
    del low_cells, high_cells

    size = 2 * sinks.size - 1
    children = np.full((size, 2), -1, dtype=index_dtype(size))
    node_parent = np.full(size, -1, dtype=index_dtype(size))
    merge_m, spill_m, node_sink = (np.full(size, np.nan) for _ in range(3))
    merge_m[:sinks.size] = node_sink[:sinks.size] = sinks_m
    merges = build_merge_tree(edge_basins, edge_spill, children, node_parent, merge_m, spill_m, node_sink)
    if merges < sinks.size - 1:
        raise ValueError("A valid elevation component has no path to the open outer boundary.")
    return DepressionHierarchy(
        heights, labels, sinks, sinks_m, edge_basins, edge_spill,
        children, node_parent, merge_m, spill_m, node_sink, directions, edge_cells,
    )


def map_volume_depressions(
    hierarchy: DepressionHierarchy, *, minimum_volume_m3: float, pixel_area_m2: float,
    depth_dtype: type[np.floating] = np.float32,
) -> VolumeDepressionMapping:
    """Retain depressions holding at least x m3 at their first remaining spill.

    Activate pixels below each ascending saddle, maintaining submerged cell
    counts and elevation sums per union-find component. A small depression
    joins a qualified neighbor; if both are small, retain their deepest sink.
    Never replace a qualified sink with a deeper but disconnected small depression.
    Depths are float64 values rounded once to depth_dtype (float32 or float16).

    Two shortcuts are exact in real arithmetic and could differ from re-testing
    every edge only at a float-rounding tie with the threshold: cells at or above
    the level where their basin's component first contains the outside are not
    activated (every depression there is then qualified or the outside), and a
    qualified root stays qualified.
    """
    retained = retain_depressions(
        hierarchy, minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2,
    )
    return map_retained_depressions(
        hierarchy.elevation, retained,
        minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2, depth_dtype=depth_dtype,
    )


def retain_depressions(
    hierarchy: DepressionHierarchy, *, minimum_volume_m3: float, pixel_area_m2: float,
) -> RetainedDepressions:
    """The volume filter of map_volume_depressions.

    With the hierarchy's edge cells, basin_spill_cells holds, per absorbed basin,
    the cell across the saddle where it spills (-1 for each retained depression's own basin).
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
        hierarchy.edge_spill_m, hierarchy.basin_sink_m,
        float(minimum_volume_m3), float(pixel_area_m2), edge_cells, spill_cells,
    )
    basin_depression, depression_sinks, depression_sink_m = assign_basins(
        parent, hierarchy.basin_sinks, hierarchy.basin_sink_m,
    )
    spill = depression_spill_levels(hierarchy.edge_basins, hierarchy.edge_spill_m, basin_depression, depression_sinks.size)
    if depression_sinks.size - 1 > np.iinfo(np.uint32).max:
        raise ValueError("Catchment labels must fit in uint32.")
    label_dtype = np.uint16 if depression_sinks.size - 1 <= np.iinfo(np.uint16).max else np.uint32
    catchments = np.empty(hierarchy.basin_labels.shape, label_dtype)
    label_catchments(hierarchy.basin_labels.reshape(-1), basin_depression, catchments.reshape(-1))
    return RetainedDepressions(
        catchments, depression_sinks, depression_sink_m, spill,
        spill_cells if hierarchy.edge_cells is not None else None,
    )


def map_retained_depressions(
    heights: NDArray[np.float32] | NDArray[np.float64], retained: RetainedDepressions,
    *, minimum_volume_m3: float, pixel_area_m2: float, depth_dtype: type[np.floating],
) -> VolumeDepressionMapping:
    """Depressions, depths and capacities of the retained depressions."""
    flat_heights, catchments = heights.reshape(-1), retained.catchment_labels.reshape(-1)
    spill = retained.spill_level_m
    spill_level_offsets, spill_level_cells = map_spill_level_cells(
        flat_heights, heights.shape[1], catchments, retained.sink_cells, spill,
    )
    depressions = label_depressions(
        flat_heights, catchments, spill_level_offsets, spill_level_cells, retained.sink_cells, spill,
    ).reshape(heights.shape)
    del spill_level_offsets, spill_level_cells
    capacity = depression_capacity(flat_heights, depressions.reshape(-1), spill, float(pixel_area_m2))
    if not np.all(capacity[1:] >= minimum_volume_m3):
        raise RuntimeError("Retained depression does not meet the minimum volume at its spill.")
    return VolumeDepressionMapping(
        retained.catchment_labels, depressions, depth_grid(heights, depressions, spill, depth_dtype),
        spill, retained.sink_elevation_m, retained.sink_cells, capacity,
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
    return find_depression_spill_edges(hierarchy.elevation, mapping)


def find_depression_spill_edges(
    heights: NDArray[np.float32] | NDArray[np.float64], mapping: VolumeDepressionMapping,
) -> NDArray[np.int64]:
    """find_spill_edges from the heights alone."""
    edges = np.full((mapping.sink_cells.size, 2), -1, dtype=np.int64)
    flat_heights = heights.reshape(-1)
    catchments = mapping.catchment_labels.reshape(-1)
    width = heights.shape[1]
    spill_level_offsets, spill_level_cells = map_spill_level_cells(
        flat_heights, width, catchments, mapping.sink_cells, mapping.spill_level_m,
    )
    missing = first_spill_edges(
        flat_heights, width, catchments, spill_level_offsets, spill_level_cells, mapping.spill_level_m, edges,
    )
    if missing:
        raise RuntimeError(f"No reachable spill edge for retained depression {missing}.")
    return edges
