"""Assemble volume-qualified depressions, catchments and runtime capacities."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .capacity import CapacityGraph, SurfaceAreas, build_capacity_graph
from .hierarchy import build_depression_hierarchy, find_spill_edges, map_volume_depressions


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
    depth_at_spill_m: NDArray[np.float32]
    valid_mask: NDArray[np.bool_]
    watersheds: tuple[Watershed, ...]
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
    Retain groups whose filling-to-spill storage meets minimum_volume_m3.
    Spatial areas are represented by shared label grids, not a full mask per
    watershed. A tied spill has one deterministic representative edge.
    This is static storage/catchment preprocessing, not a rainfall simulation.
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
    group_count = mapping.sink_indices.size
    depression_counts = np.bincount(mapping.depression_labels.ravel(), minlength=group_count)
    catchment_counts = np.bincount(mapping.catchment_labels.ravel(), minlength=group_count)
    width = hierarchy.elevation.shape[1]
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
    with np.errstate(over="raise"):
        stored_depth = mapping.depth_at_spill_m.astype(np.float32)
    return DepressionMap(
        catchment_labels=catchment_labels,
        depression_labels=_compact_labels(mapping.depression_labels),
        depth_at_spill_m=stored_depth,
        valid_mask=np.isfinite(hierarchy.elevation),
        watersheds=tuple(watersheds),
        pixel_area_m2=pixel_area_m2,
        minimum_volume_m3=minimum_volume_m3,
        capacity_graph=capacity_graph,
    )


def _compact_labels(labels: NDArray[np.int64]) -> NDArray[np.uint16] | NDArray[np.uint32]:
    maximum_id = int(labels.max())
    if maximum_id > np.iinfo(np.uint32).max or labels.min() < 0:
        raise ValueError("Watershed labels must fit in uint32.")
    if maximum_id <= np.iinfo(np.uint16).max:
        return labels.astype(np.uint16)
    return labels.astype(np.uint32)
