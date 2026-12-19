"""Classify temporary raster cells, then retain only per-node surface areas."""

from dataclasses import replace

import geopandas as gpd
import numpy as np
from numpy.typing import NDArray
from rasterio import Affine
from rasterio.features import rasterize
from shapely.geometry import Polygon

from .._kernels.surfaces import label_class_counts
from ..terrain import DepressionMap, SurfaceAreas

NODATA = 0
UNKNOWN = 1
HOUSE = 2
STREET = 3
SOIL_OFFSET = STREET + 1
SEWERED_HOUSE = 256
SEWERED_STREET = 257
PAVED = 258
SEWERED_PAVED = 259
_TILE_SIZE = 512


def _grid_polygon(transform: Affine, height: int, width: int) -> Polygon:
    return Polygon([
        transform * (0, 0), transform * (width, 0),
        transform * (width, height), transform * (0, height),
    ])


def _coverage(
    features: gpd.GeoDataFrame,
    region: Polygon,
    transform: Affine,
    shape: tuple[int, int],
) -> NDArray[np.bool_]:
    candidates = features.sindex.query(region, predicate="intersects")
    if not len(candidates):
        return np.zeros(shape, dtype=bool)
    return rasterize(
        ((geometry, 1) for geometry in features.geometry.iloc[candidates]),
        out_shape=shape, transform=transform, fill=0, dtype="uint8",
        all_touched=False,
    ).astype(bool)


def soil_classes(soil: gpd.GeoDataFrame | None) -> tuple[str, ...]:
    """Soil labels in raster-code order: label i gets code SOIL_OFFSET + i."""
    return () if soil is None else tuple(sorted(soil["soil_class"].unique()))


def create_surface_mapping(
    buildings: gpd.GeoDataFrame,
    roads: gpd.GeoDataFrame,
    *,
    soil: gpd.GeoDataFrame | None = None,
    sewered: gpd.GeoDataFrame | None = None,
    paved: gpd.GeoDataFrame | None = None,
    transform: Affine,
    valid_mask: NDArray[np.bool_],
) -> NDArray[np.uint8] | NDArray[np.uint16]:
    """Return temporary classes on the exact depression grid from validated input layers.

    Classes: 0 NoData, 1 unknown ground, 2 house, 3 street, then one code per soil_classes label,
    and 258 paved. Each pixel centre has one class, with priority house > street > paved > soil.
    Road centrelines are buffered by half their width_m, with round end caps.
    Uncovered valid ground remains unknown; different soil classes overlapping
    at an exposed pixel raise an error instead of depending on feature order.

    With a sewered or paved layer, use a temporary uint16 grid: 256/257/259 are sewered
    house/street/paved, preserving soil codes. Without either, dtype is uint8.
    """
    if (
        valid_mask.ndim != 2 or not valid_mask.size
        or valid_mask.dtype != np.bool_
    ):
        raise ValueError("valid_mask must be a nonempty two-dimensional boolean grid.")
    pixel_area_m2 = abs(transform.a * transform.e - transform.b * transform.d)
    if not np.isfinite(tuple(transform)).all() or pixel_area_m2 == 0:
        raise ValueError("Surface mapping requires a finite, nondegenerate grid transform.")
    height, width = valid_mask.shape
    if not roads.empty:
        buffered = roads.geometry.buffer(roads["width_m"] / 2)
        roads = gpd.GeoDataFrame(geometry=buffered, crs=roads.crs)
    labels = soil_classes(soil)
    if SOIL_OFFSET + len(labels) > SEWERED_HOUSE:
        limit = SEWERED_HOUSE - SOIL_OFFSET
        raise ValueError(f"At most {limit} soil classes fit the class raster.")
    soil_groups = [] if soil is None else [
        (SOIL_OFFSET + labels.index(label), frame) for label, frame in soil.groupby("soil_class")
    ]
    dtype = np.uint16 if sewered is not None or paved is not None else np.uint8
    result = np.empty(valid_mask.shape, dtype=dtype)
    for row in range(0, height, _TILE_SIZE):
        for col in range(0, width, _TILE_SIZE):
            valid = valid_mask[row:row + _TILE_SIZE, col:col + _TILE_SIZE]
            tile_transform = transform * Affine.translation(col, row)
            tile_region = _grid_polygon(tile_transform, *valid.shape)
            tile = np.where(valid, UNKNOWN, NODATA).astype(dtype)
            tile[valid & _coverage(roads, tile_region, tile_transform, valid.shape)] = STREET
            tile[valid & _coverage(buildings, tile_region, tile_transform, valid.shape)] = HOUSE
            if paved is not None:
                tile[(tile == UNKNOWN) & _coverage(paved, tile_region, tile_transform, valid.shape)] = PAVED
            if sewered is not None:
                connected = _coverage(sewered, tile_region, tile_transform, valid.shape)
                tile[(tile == HOUSE) & connected] = SEWERED_HOUSE
                tile[(tile == STREET) & connected] = SEWERED_STREET
                tile[(tile == PAVED) & connected] = SEWERED_PAVED
            exposed = tile == UNKNOWN
            for soil_class, group in soil_groups:
                covered = exposed & _coverage(group, tile_region, tile_transform, valid.shape)
                if np.any(covered & (tile != UNKNOWN) & (tile != soil_class)):
                    raise ValueError("Different soil classes overlap at exposed pixel centres.")
                tile[covered] = soil_class
            result[row:row + _TILE_SIZE, col:col + _TILE_SIZE] = tile
    return result


def add_surface_areas(
    depressions: DepressionMap,
    surface_mapping: NDArray[np.uint8] | NDArray[np.uint16],
    soil_labels: tuple[str, ...] = (),
) -> DepressionMap:
    """Consume class cells into exclusive m2 summaries; retain no class raster.

    soil_labels names the soil codes in order (see soil_classes).

    Return a new map sharing its existing geometry. Each leaf catchment and
    its capacity node share one SurfaceAreas record; parent areas sum their
    direct children, so callers must not sum parents and descendants together.
    The supplied map and raster are not modified.
    """
    if (
        surface_mapping.shape != depressions.catchment_labels.shape
        or surface_mapping.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16))
    ):
        raise ValueError("Surface classes must be a uint8/uint16 array matching the depression grid.")
    last_class = STREET + len(soil_labels)
    unused_codes = (surface_mapping > last_class) & (surface_mapping < SEWERED_HOUSE)
    if np.any(unused_codes) or np.any(surface_mapping > SEWERED_PAVED):
        raise ValueError(f"Surface classes must use codes 0 through {last_class}, or 256 through 259.")
    graph = depressions.capacity_graph
    class_count = SEWERED_PAVED + 1
    leaf_counts, mismatch = label_class_counts(
        depressions.catchment_labels.reshape(-1), surface_mapping.reshape(-1),
        depressions.valid_mask.reshape(-1), graph.leaf_count + 1, class_count, NODATA,
    )
    if mismatch:
        raise ValueError("Surface NoData must match the depression valid mask exactly.")
    counts = np.zeros((len(graph.nodes) + 1, class_count), dtype=np.int64)
    counts[:graph.leaf_count + 1] = leaf_counts
    areas = {}
    for node in graph.nodes:
        if node.children is not None:
            counts[node.node_id] = sum(counts[child] for child in node.children)
        node_counts = counts[node.node_id]
        area = depressions.pixel_area_m2
        areas[node.node_id] = SurfaceAreas(
            house_area_m2=float((node_counts[HOUSE] + node_counts[SEWERED_HOUSE]) * area),
            street_area_m2=float((node_counts[STREET] + node_counts[SEWERED_STREET]) * area),
            soil_areas_m2={
                label: float(node_counts[SOIL_OFFSET + index] * area)
                for index, label in enumerate(soil_labels)
                if node_counts[SOIL_OFFSET + index]
            },
            unknown_area_m2=float(node_counts[UNKNOWN] * area),
            sewered_house_area_m2=float(node_counts[SEWERED_HOUSE] * area),
            sewered_street_area_m2=float(node_counts[SEWERED_STREET] * area),
            paved_area_m2=float((node_counts[PAVED] + node_counts[SEWERED_PAVED]) * area),
            sewered_paved_area_m2=float(node_counts[SEWERED_PAVED] * area),
        )
    return replace(
        depressions,
        catchments=tuple(
            replace(catchment, surface_areas=areas[catchment.catchment_id])
            for catchment in depressions.catchments
        ),
        capacity_graph=replace(
            graph, nodes=tuple(
                replace(node, surface_areas=areas[node.node_id]) for node in graph.nodes
            ),
        ),
    )
