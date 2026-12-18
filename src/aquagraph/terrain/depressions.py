"""Assemble volume-qualified depressions, catchments and runtime capacities."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._kernels import as_heights
from .._kernels.depressions import label_counts
from .capacity import CapacityGraph, SurfaceAreas, build_capacity_graph
from .hierarchy import build_depression_hierarchy, find_group_spill_edges, map_group_cells, retain_groups


@dataclass(frozen=True)
class Watershed:
    """One retained group; all pixel coordinates are zero-based (row, column).

    The spillover point is the last pixel inside this catchment; its target
    lies in downstream_watershed_id (0 denotes exterior-draining terrain).
    """

    watershed_id: int
    depression_area_m2: float
    catchment_area_m2: float
    storage_volume_m3: float
    spill_elevation_m: float
    floor_elevation_m: float
    bottom_point: tuple[int, int]
    spillover_point: tuple[int, int]
    spillover_target: tuple[int, int]
    downstream_watershed_id: int
    surface_areas: SurfaceAreas | None = None


@dataclass(frozen=True)
class DepressionMap:
    """Shared spatial grids and watershed records, all held in memory.

    Positive labels match watershed_id; 0 means no retained group.
    valid_mask distinguishes NoData from valid cells draining outside.
    Watershed records are ordered by ID; record index equals watershed_id - 1.
    """

    catchment_labels: NDArray[np.uint16] | NDArray[np.uint32]
    depression_labels: NDArray[np.uint16] | NDArray[np.uint32]
    depth_at_spill_m: NDArray[np.float32] | NDArray[np.float16]
    valid_mask: NDArray[np.bool_]
    watersheds: tuple[Watershed, ...]
    pixel_area_m2: float
    minimum_volume_m3: float
    capacity_graph: CapacityGraph


@dataclass(frozen=True)
class Drainage:
    """Where water goes from every cell, kept only until capture sites are compiled.

    flow_directions holds each cell's code (_kernels.drainage); basin_sinks is each basin's
    sink cell in ascending order (entry 0 is -1, the outside); basin_spill_cells is the cell
    an absorbed basin spills to, -1 for each watershed's own lowest basin.
    """

    flow_directions: NDArray[np.uint8]
    basin_sinks: NDArray[np.int32] | NDArray[np.int64]
    basin_spill_cells: NDArray[np.int32] | NDArray[np.int64]


def build_depression_map(
    elevation: ArrayLike, *, minimum_volume_m3: float, pixel_area_m2: float,
    open_boundary_mask: NDArray[np.bool_] | None = None,
    depth_dtype: type[np.floating] = np.float32,
) -> DepressionMap:
    """Analyze a 2-D elevation array in metres without file I/O or input mutation.

    Supply the area of one uniform grid cell in square metres. Masked and
    nonfinite cells are barriers; the outer rectangle is an open outlet.
    open_boundary_mask optionally marks additional valid outlet cells along
    a polygon boundary; it must be a boolean grid matching elevation.
    Retain groups whose filling-to-spill storage meets minimum_volume_m3.
    Spatial areas are represented by shared label grids, not a full mask per
    watershed. A tied spill has one deterministic representative edge.
    depth_at_spill_m is stored as np.float32 (default) or np.float16, each
    the float64 depth rounded once.
    This is static storage/catchment preprocessing, not a rainfall simulation.
    The hierarchy is released before the groups' cells are mapped, which lowers
    the peak memory.
    """
    return build_depression_map_and_drainage(
        elevation, minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2,
        open_boundary_mask=open_boundary_mask, depth_dtype=depth_dtype, keep_drainage=False,
    )[0]


def build_depression_map_and_drainage(
    elevation: ArrayLike, *, minimum_volume_m3: float, pixel_area_m2: float,
    open_boundary_mask: NDArray[np.bool_] | None = None,
    depth_dtype: type[np.floating] = np.float32, keep_drainage: bool = True,
) -> tuple[DepressionMap, Drainage | None]:
    """build_depression_map, plus the Drainage when keep_drainage (1 B/cell and 2 indices per basin more)."""
    heights = np.ascontiguousarray(as_heights(elevation))
    hierarchy = build_depression_hierarchy(
        heights, open_boundary_mask=open_boundary_mask, keep_drainage=keep_drainage,
    )
    groups = retain_groups(
        hierarchy, minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2,
    )
    drainage = None
    if keep_drainage:
        drainage = Drainage(hierarchy.flow_directions, hierarchy.basin_sinks, groups.basin_spill_cells)
    del hierarchy
    mapping = map_group_cells(
        heights, groups, minimum_volume_m3=minimum_volume_m3,
        pixel_area_m2=pixel_area_m2, depth_dtype=depth_dtype,
    )
    spill_edges = find_group_spill_edges(heights, mapping)
    capacity_graph = build_capacity_graph(heights, mapping.catchment_labels, pixel_area_m2=pixel_area_m2)
    group_count = mapping.sink_indices.size
    depression_counts = label_counts(mapping.depression_labels.reshape(-1), group_count)
    catchment_counts = label_counts(mapping.catchment_labels.reshape(-1), group_count)
    width = heights.shape[1]
    catchments = mapping.catchment_labels.ravel()
    watersheds = []
    for group in range(1, group_count):
        source, target = (int(index) for index in spill_edges[group])
        watersheds.append(Watershed(
            watershed_id=group,
            depression_area_m2=float(depression_counts[group] * pixel_area_m2),
            catchment_area_m2=float(catchment_counts[group] * pixel_area_m2),
            storage_volume_m3=float(mapping.storage_volume_m3[group]),
            spill_elevation_m=float(mapping.spill_elevation_m[group]),
            floor_elevation_m=float(mapping.floor_elevation_m[group]),
            bottom_point=divmod(int(mapping.sink_indices[group]), width),
            spillover_point=divmod(source, width),
            spillover_target=divmod(target, width),
            downstream_watershed_id=int(catchments[target]),
        ))
    return DepressionMap(
        catchment_labels=mapping.catchment_labels,
        depression_labels=mapping.depression_labels,
        depth_at_spill_m=mapping.depth_at_spill_m,
        valid_mask=np.isfinite(heights),
        watersheds=tuple(watersheds),
        pixel_area_m2=pixel_area_m2,
        minimum_volume_m3=minimum_volume_m3,
        capacity_graph=capacity_graph,
    ), drainage
