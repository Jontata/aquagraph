"""Assemble volume-qualified depressions, catchments and runtime capacities."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .capacity import CapacityGraph, SurfaceAreas, build_capacity_graph
from .hierarchy import build_depression_hierarchy, find_spill_edges, map_volume_depressions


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
    depth_at_spill_m: NDArray[np.float32]
    valid_mask: NDArray[np.bool_]
    catchments: tuple[Catchment, ...]
    pixel_area_m2: float
    minimum_volume_m3: float
    capacity_graph: CapacityGraph


def build_depression_map(
    elevation: ArrayLike, *, minimum_volume_m3: float, pixel_area_m2: float,
    open_boundary_mask: NDArray[np.bool_] | None = None,
) -> DepressionMap:
    """Analyze a 2-D elevation array in metres without file I/O or input mutation.

    Supply the area of one uniform grid cell in square metres. Masked and
    nonfinite cells are barriers; the outer rectangle is an open outlet.
    open_boundary_mask optionally marks additional valid outlet cells along
    a polygon boundary; it must be a boolean grid matching elevation.
    Retain depressions whose capacity meets minimum_volume_m3.
    Spatial areas are represented by shared label grids, not a full mask per
    catchment. A tied spill has one deterministic representative edge.
    This is static depression/catchment preprocessing, not a rainfall simulation.
    """
    hierarchy = build_depression_hierarchy(elevation, open_boundary_mask=open_boundary_mask)
    mapping = map_volume_depressions(
        hierarchy, minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2,
    )
    spill_edges = find_spill_edges(hierarchy, mapping)
    catchment_labels = _compact_labels(mapping.catchment_labels)
    capacity_graph = build_capacity_graph(
        hierarchy.elevation, catchment_labels, pixel_area_m2=pixel_area_m2,
    )
    catchment_count = mapping.sink_cells.size
    depression_counts = np.bincount(mapping.depression_labels.ravel(), minlength=catchment_count)
    catchment_counts = np.bincount(mapping.catchment_labels.ravel(), minlength=catchment_count)
    width = hierarchy.elevation.shape[1]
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
    with np.errstate(over="raise"):
        stored_depth = mapping.depth_at_spill_m.astype(np.float32)
    return DepressionMap(
        catchment_labels=catchment_labels,
        depression_labels=_compact_labels(mapping.depression_labels),
        depth_at_spill_m=stored_depth,
        valid_mask=np.isfinite(hierarchy.elevation),
        catchments=tuple(catchments),
        pixel_area_m2=pixel_area_m2,
        minimum_volume_m3=minimum_volume_m3,
        capacity_graph=capacity_graph,
    )


def _compact_labels(labels: NDArray[np.int64]) -> NDArray[np.uint16] | NDArray[np.uint32]:
    maximum_id = int(labels.max())
    if maximum_id > np.iinfo(np.uint32).max or labels.min() < 0:
        raise ValueError("Catchment labels must fit in uint32.")
    if maximum_id <= np.iinfo(np.uint16).max:
        return labels.astype(np.uint16)
    return labels.astype(np.uint32)
