"""Build depression merge hierarchies and filter by filling-to-spill volume."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._kernels import as_heights, index_dtype
from .._kernels.grid import adjacent_label_pairs
from .._kernels.hierarchy import (
    basin_sinks,
    build_merge_tree,
    filter_by_volume,
    first_spill_edges,
    group_basins,
    group_spill_levels,
    map_depressions,
    map_pools,
)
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


@dataclass(frozen=True)
class VolumeDepressionMapping:
    """Volume-qualified depression/catchment IDs; 0 means no retained group.

    Spill/floor/sink/storage vectors are indexed by group ID; 0 is unused.
    Depths describe separate filling-to-spill states, not one rainfall event.
    """

    catchment_labels: NDArray[np.int32] | NDArray[np.int64]
    depression_labels: NDArray[np.int32] | NDArray[np.int64]
    depth_at_spill_m: NDArray[np.float32]
    spill_elevation_m: NDArray[np.float64]
    floor_elevation_m: NDArray[np.float64]
    sink_indices: NDArray[np.int32] | NDArray[np.int64]
    storage_volume_m3: NDArray[np.float64]


def build_depression_hierarchy(
    elevation: ArrayLike, *, open_boundary_mask: NDArray[np.bool_] | None = None,
) -> DepressionHierarchy:
    """Flood unrounded basins through ascending saddles with an open outer edge.

    The minimum saddle graph of downhill catchments preserves the raster's
    sublevel-set connectivity, allowing union-find flooding at basin rather than
    individual-pixel scale. NoData is a barrier, not an invented elevation.
    Edges are ordered by (spill, lower basin, higher basin).
    """
    heights = np.ascontiguousarray(as_heights(elevation))
    base = _map_downhill(heights, open_boundary_mask)
    labels = base.labels
    sinks = basin_sinks(base.sink_indices.reshape(-1), labels.reshape(-1), int(labels.max()) + 1)
    del base
    flat_heights = heights.reshape(-1)
    floors = np.full(sinks.size, -np.inf)
    floors[1:] = flat_heights[sinks[1:]]
    lows, highs, edge_spill, _, _ = adjacent_label_pairs(
        flat_heights, labels.reshape(-1), heights.shape[1], sinks.size,
    )
    edge_basins = np.column_stack((lows, highs))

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
        children, node_parent, merge_m, spill_m, node_floor,
    )


def map_volume_depressions(
    hierarchy: DepressionHierarchy, *, minimum_volume_m3: float, pixel_area_m2: float,
) -> VolumeDepressionMapping:
    """Retain basins storing at least x m3 at their first remaining spill.

    Activate pixels below each ascending saddle, maintaining submerged cell
    counts and elevation sums per union-find component. A small-volume basin
    joins a qualified neighbor; if both are small, retain their deepest bottom.
    Never replace a qualified bottom with a deeper but disconnected small pit.

    Two shortcuts are exact in real arithmetic and could differ from re-testing
    every edge only at a float-rounding tie with the threshold: cells at or above
    the level where their basin's component first contains the outside are not
    activated (every group there is then qualified or the outside), and a
    qualified root stays qualified.
    """
    if not np.isfinite(minimum_volume_m3) or minimum_volume_m3 <= 0:
        raise ValueError("minimum_volume_m3 must be finite and positive.")
    if not np.isfinite(pixel_area_m2) or pixel_area_m2 <= 0:
        raise ValueError("pixel_area_m2 must be finite and positive.")
    parent = filter_by_volume(
        hierarchy.elevation.reshape(-1), hierarchy.basin_labels.reshape(-1),
        hierarchy.node_parent, hierarchy.node_merge_m, hierarchy.edge_basins,
        hierarchy.edge_spill_m, hierarchy.basin_floor_m,
        float(minimum_volume_m3), float(pixel_area_m2),
    )
    result, overflow = _map_basin_groups(hierarchy, parent, pixel_area_m2=pixel_area_m2)
    if not np.all(result.storage_volume_m3[1:] >= minimum_volume_m3):
        raise RuntimeError("Retained basin does not meet the minimum volume at its spill.")
    if overflow:
        raise FloatingPointError("overflow encountered in cast")
    return result


def _map_basin_groups(
    hierarchy: DepressionHierarchy, parent: NDArray[np.int64], *, pixel_area_m2: float,
) -> tuple[VolumeDepressionMapping, bool]:
    """The mapping, and whether a depth overflowed float32."""
    shape = hierarchy.elevation.shape
    heights = hierarchy.elevation.reshape(-1)
    basin_group, group_sinks, group_floors = group_basins(
        parent, hierarchy.basin_sinks, hierarchy.basin_floor_m,
    )
    catchments = basin_group[hierarchy.basin_labels]
    spill = group_spill_levels(hierarchy.edge_basins, hierarchy.edge_spill_m, basin_group, group_sinks.size)
    pool_offsets, pool_cells = map_pools(heights, shape[1], catchments.reshape(-1), group_sinks, spill)
    depressions, depth, storage, overflow = map_depressions(
        heights, catchments.reshape(-1), pool_offsets, pool_cells, group_sinks, spill, float(pixel_area_m2),
    )
    mapping = VolumeDepressionMapping(
        catchments, depressions.reshape(shape), depth.reshape(shape), spill, group_floors,
        group_sinks, storage,
    )
    return mapping, overflow


def find_spill_edges(
    hierarchy: DepressionHierarchy, mapping: VolumeDepressionMapping,
) -> NDArray[np.int64]:
    """Return (last inside pixel, first outside pixel), indexed by group ID.

    Follow the retained bottom's connected pool through cells at or below its
    spill level, including dry saddle cells. Choose the lexicographically first
    source/target pair when multiple boundary edges spill at the same level.
    Index 0 is unused; pixel indices are flattened in C order.
    """
    edges = np.full((mapping.sink_indices.size, 2), -1, dtype=np.int64)
    heights = hierarchy.elevation.reshape(-1)
    catchments = mapping.catchment_labels.reshape(-1)
    width = hierarchy.elevation.shape[1]
    pool_offsets, pool_cells = map_pools(
        heights, width, catchments, mapping.sink_indices, mapping.spill_elevation_m,
    )
    missing = first_spill_edges(
        heights, width, catchments, pool_offsets, pool_cells, mapping.spill_elevation_m, edges,
    )
    if missing:
        raise RuntimeError(f"No reachable spill edge for retained group {missing}.")
    return edges
