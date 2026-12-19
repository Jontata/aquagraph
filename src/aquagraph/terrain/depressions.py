"""Assemble volume-qualified depressions, catchments and runtime capacities."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._kernels import as_heights
from .._kernels.depressions import label_counts
from .capacity import CapacityGraph, SurfaceAreas, build_capacity_graph
from .hierarchy import build_depression_hierarchy, find_depression_spill_edges, map_retained_depressions, retain_depressions


@dataclass(frozen=True)
class Catchment:
    """One retained depression and its catchment; all pixel coordinates are zero-based (row, column).

    The spill point is the last pixel inside this catchment; its target
    lies in downstream_catchment_id (0 denotes terrain draining outside).
    """

    catchment_id: int
    depression_area_m2: float
    catchment_area_m2: float
    depression_capacity_m3: float
    spill_level_m: float
    sink_elevation_m: float
    sink_point: tuple[int, int]
    spill_point: tuple[int, int]
    spill_target: tuple[int, int]
    downstream_catchment_id: int
    surface_areas: SurfaceAreas | None = None


@dataclass(frozen=True)
class DepressionMap:
    """Shared spatial grids and catchment records, all held in memory.

    Positive labels match catchment_id; 0 means no retained depression.
    valid_mask distinguishes NoData from valid cells draining outside.
    Catchment records are ordered by ID; record index equals catchment_id - 1.
    """

    catchment_labels: NDArray[np.uint16] | NDArray[np.uint32]
    depression_labels: NDArray[np.uint16] | NDArray[np.uint32]
    depth_at_spill_m: NDArray[np.float32] | NDArray[np.float16]
    valid_mask: NDArray[np.bool_]
    catchments: tuple[Catchment, ...]
    pixel_area_m2: float
    minimum_volume_m3: float
    capacity_graph: CapacityGraph


@dataclass(frozen=True)
class FlowPaths:
    """Where water goes from every cell, kept only until capture sites are compiled.

    flow_directions holds each cell's code (_kernels.flow_paths); basin_sinks is each basin's
    sink cell in ascending order (entry 0 is -1, the outside); basin_spill_cells is the cell
    an absorbed basin spills to, -1 for each catchment's own lowest basin.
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
    Retain depressions whose capacity meets minimum_volume_m3.
    Spatial areas are represented by shared label grids, not a full mask per
    catchment. A tied spill has one deterministic representative edge.
    depth_at_spill_m is stored as np.float32 (default) or np.float16, each
    the float64 depth rounded once.
    This is static depression/catchment preprocessing, not a rainfall simulation.
    The hierarchy is released before the retained depressions' cells are mapped, which lowers
    the peak memory.
    """
    return build_depression_map_and_flow_paths(
        elevation, minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2,
        open_boundary_mask=open_boundary_mask, depth_dtype=depth_dtype, keep_flow_paths=False,
    )[0]


def build_depression_map_and_flow_paths(
    elevation: ArrayLike, *, minimum_volume_m3: float, pixel_area_m2: float,
    open_boundary_mask: NDArray[np.bool_] | None = None,
    depth_dtype: type[np.floating] = np.float32, keep_flow_paths: bool = True,
) -> tuple[DepressionMap, FlowPaths | None]:
    """build_depression_map, plus the FlowPaths when keep_flow_paths (1 B/cell and 2 indices per basin more)."""
    heights = np.ascontiguousarray(as_heights(elevation))
    hierarchy = build_depression_hierarchy(
        heights, open_boundary_mask=open_boundary_mask, keep_flow_paths=keep_flow_paths,
    )
    retained = retain_depressions(
        hierarchy, minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2,
    )
    flow_paths = None
    if keep_flow_paths:
        flow_paths = FlowPaths(hierarchy.flow_directions, hierarchy.basin_sinks, retained.basin_spill_cells)
    del hierarchy
    mapping = map_retained_depressions(
        heights, retained, minimum_volume_m3=minimum_volume_m3,
        pixel_area_m2=pixel_area_m2, depth_dtype=depth_dtype,
    )
    spill_edges = find_depression_spill_edges(heights, mapping)
    capacity_graph = build_capacity_graph(heights, mapping.catchment_labels, pixel_area_m2=pixel_area_m2)
    catchment_count = mapping.sink_cells.size
    depression_counts = label_counts(mapping.depression_labels.reshape(-1), catchment_count)
    catchment_counts = label_counts(mapping.catchment_labels.reshape(-1), catchment_count)
    width = heights.shape[1]
    flat_labels = mapping.catchment_labels.ravel()
    catchments = []
    for catchment_id in range(1, catchment_count):
        source, target = (int(index) for index in spill_edges[catchment_id])
        catchments.append(Catchment(
            catchment_id=catchment_id,
            depression_area_m2=float(depression_counts[catchment_id] * pixel_area_m2),
            catchment_area_m2=float(catchment_counts[catchment_id] * pixel_area_m2),
            depression_capacity_m3=float(mapping.depression_capacity_m3[catchment_id]),
            spill_level_m=float(mapping.spill_level_m[catchment_id]),
            sink_elevation_m=float(mapping.sink_elevation_m[catchment_id]),
            sink_point=divmod(int(mapping.sink_cells[catchment_id]), width),
            spill_point=divmod(source, width),
            spill_target=divmod(target, width),
            downstream_catchment_id=int(flat_labels[target]),
        ))
    return DepressionMap(
        catchment_labels=mapping.catchment_labels,
        depression_labels=mapping.depression_labels,
        depth_at_spill_m=mapping.depth_at_spill_m,
        valid_mask=np.isfinite(heights),
        catchments=tuple(catchments),
        pixel_area_m2=pixel_area_m2,
        minimum_volume_m3=minimum_volume_m3,
        capacity_graph=capacity_graph,
    ), flow_paths
