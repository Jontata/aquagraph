"""Classify temporary raster cells, then retain only per-node surface areas."""

from dataclasses import replace
from pathlib import Path

import geopandas as gpd
import numpy as np
import yaml
from numpy.typing import NDArray
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.warp import transform_bounds
from shapely.geometry import Polygon

from depression_map import DepressionMap, SurfaceAreas

NODATA = 0
UNKNOWN = 1
HOUSE = 2
STREET = 3
SOIL_OFFSET = 3
SEWERED_HOUSE = 256
SEWERED_STREET = 257
_TILE_SIZE = 512


def _grid_polygon(transform: Affine, height: int, width: int) -> Polygon:
    return Polygon([
        transform * (0, 0), transform * (width, 0),
        transform * (width, height), transform * (0, height),
    ])


def _read_features(
    path: str | Path,
    *,
    layer: str | None,
    columns: list[str],
    region: Polygon,
    crs: CRS,
    geometry_types: tuple[str, ...],
) -> gpd.GeoDataFrame:
    schema = gpd.read_file(path, layer=layer, rows=0)
    if schema.crs is None:
        raise ValueError(f"{path}: {layer or 'features'} need a CRS.")
    if not set(columns).issubset(schema.columns):
        raise ValueError(f"{path}: {layer or 'features'} require columns {columns}.")
    bounds = transform_bounds(crs, schema.crs, *region.bounds, densify_pts=21)
    features = gpd.read_file(path, layer=layer, columns=columns, bbox=bounds)
    if (
        features.geometry.isna().any() or features.geometry.is_empty.any()
        or not features.geometry.is_valid.all()
        or not features.geom_type.isin(geometry_types).all()
    ):
        raise ValueError(f"{path}: {layer or 'features'} contain invalid or unsupported geometries.")
    features = features.to_crs(crs)
    return features.loc[features.intersects(region)].copy()


def _road_widths(config_path: str | Path | None) -> dict[str, float]:
    path = Path(config_path) if config_path is not None else Path(__file__).with_name("config.yaml")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("road_widths_m"), dict):
        raise ValueError("Surface config must contain a road_widths_m mapping.")
    widths = {}
    for category, value in config["road_widths_m"].items():
        if category == "Fiktiv" or value is None:
            continue
        if (
            not isinstance(category, str) or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value) or value <= 0
        ):
            raise ValueError(f"Road width for {category!r} must be finite and positive.")
        widths[category] = float(value)
    return widths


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


def create_surface_mapping(
    land_cover: str | Path,
    soil_properties: str | Path,
    *,
    transform: Affine,
    crs: CRS,
    valid_mask: NDArray[np.bool_],
    config_path: str | Path | None = None,
    sewer_catchments: str | Path | None = None,
) -> NDArray[np.uint8] | NDArray[np.uint16]:
    """Return temporary classes on the exact depression grid, without file I/O writes.

    Classes: 0 NoData, 1 unknown soil, 2 house, 3 street, 3 + JB_nr soil.
    JB_nr must be an integer in [1, 252]. Each pixel centre has one class,
    with priority house > street > soil. Fictitious road segments are ignored;
    all other categories occurring near the grid require a configured width.
    Road buffers use half the configured full width, with round end caps.
    Uncovered valid ground remains unknown; conflicting exposed soil types
    raise an error instead of depending on feature order.

    With sewer_catchments, use a temporary uint16 grid: 2/3 are nonsewered
    house/street and 256/257 are sewered house/street, preserving soil codes.
    Existing Plandata type1201a 1, 2 and 4 imply stormwater sewer service for
    both roofs and roads. Types 3, 5, 6 and uncovered areas count as nonsewered.
    Planned type1201b and completion years never establish a connection.
    Without sewer data, no sewer connections are assumed and dtype is uint8.
    """
    if (
        valid_mask.ndim != 2 or not valid_mask.size
        or valid_mask.dtype != np.bool_
    ):
        raise ValueError("valid_mask must be a nonempty two-dimensional boolean grid.")
    crs = CRS.from_user_input(crs)
    if not crs.is_projected or crs.linear_units_factor[1] != 1:
        raise ValueError("Surface mapping requires a projected metre CRS.")
    if (
        not np.isfinite(tuple(transform)).all()
        or abs(transform.a * transform.e - transform.b * transform.d) == 0
    ):
        raise ValueError("Surface mapping requires a finite, nondegenerate grid transform.")
    widths = _road_widths(config_path)
    height, width = valid_mask.shape
    region = _grid_polygon(transform, height, width)
    houses = _read_features(
        land_cover, layer="bygning", columns=[], region=region, crs=crs,
        geometry_types=("Polygon", "MultiPolygon"),
    )
    margin = max(widths.values(), default=0) / 2
    road_region = region.envelope.buffer(margin).envelope
    roads = _read_features(
        land_cover, layer="vejmidte", columns=["vejkategori"],
        region=road_region, crs=crs, geometry_types=("LineString", "MultiLineString"),
    )
    roads = roads.loc[roads["vejkategori"] != "Fiktiv"].copy()
    missing = roads.loc[~roads["vejkategori"].isin(widths), "vejkategori"]
    if not missing.empty:
        categories = sorted({str(value) for value in missing})
        raise ValueError(f"Road categories need finite positive widths in config: {categories}.")
    if not roads.empty:
        roads.geometry = roads.geometry.buffer(roads["vejkategori"].map(widths) / 2)
    soils = _read_features(
        soil_properties, layer=None, columns=["JB_nr"], region=region, crs=crs,
        geometry_types=("Polygon", "MultiPolygon"),
    )
    soil_numbers = soils["JB_nr"].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(soil_numbers).all()
        or np.any(soil_numbers != np.floor(soil_numbers))
        or np.any((soil_numbers < 1) | (soil_numbers > 252))
    ):
        raise ValueError("Soil JB_nr values must be integers from 1 through 252.")
    soils = soils.assign(JB_nr=soil_numbers.astype(np.uint16))
    soil_groups = list(soils.groupby("JB_nr"))
    sewers = None
    nonsewers = None
    if sewer_catchments is not None:
        catchments = _read_features(
            sewer_catchments, layer=None, columns=["type1201a"], region=region, crs=crs,
            geometry_types=("Polygon", "MultiPolygon"),
        )
        sewer_types = catchments["type1201a"]
        if sewer_types.isna().any() or not sewer_types.isin((1, 2, 3, 4, 5, 6)).all():
            raise ValueError("Existing sewer type1201a must contain integer codes 1 through 6.")
        if not sewer_types.empty and sewer_types.dtype.kind not in "iu":
            raise ValueError("Existing sewer type1201a must contain integer codes 1 through 6.")
        served = sewer_types.isin((1, 2, 4))
        sewers = catchments.loc[served]
        nonsewers = catchments.loc[~served]
    dtype = np.uint16 if sewer_catchments is not None else np.uint8
    result = np.empty(valid_mask.shape, dtype=dtype)
    for row in range(0, height, _TILE_SIZE):
        for col in range(0, width, _TILE_SIZE):
            valid = valid_mask[row:row + _TILE_SIZE, col:col + _TILE_SIZE]
            tile_transform = transform * Affine.translation(col, row)
            tile_region = _grid_polygon(tile_transform, *valid.shape)
            tile = np.where(valid, UNKNOWN, NODATA).astype(dtype)
            tile[valid & _coverage(roads, tile_region, tile_transform, valid.shape)] = STREET
            tile[valid & _coverage(houses, tile_region, tile_transform, valid.shape)] = HOUSE
            if sewers is not None and nonsewers is not None:
                connected = _coverage(sewers, tile_region, tile_transform, valid.shape)
                impervious = (tile == HOUSE) | (tile == STREET)
                if np.any(
                    impervious & connected
                    & _coverage(nonsewers, tile_region, tile_transform, valid.shape)
                ):
                    raise ValueError("Conflicting existing sewer types overlap on house/street pixels.")
                tile[(tile == HOUSE) & connected] = SEWERED_HOUSE
                tile[(tile == STREET) & connected] = SEWERED_STREET
            exposed = tile == UNKNOWN
            for jb_nr, group in soil_groups:
                covered = exposed & _coverage(group, tile_region, tile_transform, valid.shape)
                soil_class = SOIL_OFFSET + int(jb_nr)
                if np.any(covered & (tile != UNKNOWN) & (tile != soil_class)):
                    raise ValueError("Different soil JB_nr classes overlap at exposed pixel centres.")
                tile[covered] = soil_class
            result[row:row + _TILE_SIZE, col:col + _TILE_SIZE] = tile
    return result


def add_surface_areas(
    depressions: DepressionMap,
    surface_mapping: NDArray[np.uint8] | NDArray[np.uint16],
) -> DepressionMap:
    """Consume class cells into exclusive m2 summaries; retain no class raster.

    Return a new map sharing its existing geometry. Each leaf watershed and
    its capacity node share one SurfaceAreas record; parent areas sum their
    direct children, so callers must not sum parents and descendants together.
    The supplied map and raster are not modified.
    """
    if (
        surface_mapping.shape != depressions.catchment_labels.shape
        or surface_mapping.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16))
    ):
        raise ValueError("Surface classes must be a uint8/uint16 array matching the depression grid.")
    if np.any(surface_mapping > SEWERED_STREET):
        raise ValueError("Surface classes must use codes 0 through 257.")
    graph = depressions.capacity_graph
    class_count = SEWERED_STREET + 1
    counts = np.zeros((len(graph.nodes) + 1, class_count), dtype=np.int64)
    height, width = surface_mapping.shape
    for row in range(0, height, _TILE_SIZE):
        for col in range(0, width, _TILE_SIZE):
            selection = np.s_[row:row + _TILE_SIZE, col:col + _TILE_SIZE]
            tile = surface_mapping[selection]
            valid = depressions.valid_mask[selection]
            if np.any(valid & (tile == NODATA)) or np.any(~valid & (tile != NODATA)):
                raise ValueError("Surface NoData must match the depression valid mask exactly.")
            joint = depressions.catchment_labels[selection].astype(np.int64) * class_count + tile
            counts[:graph.leaf_count + 1] += np.bincount(
                joint.ravel(), minlength=(graph.leaf_count + 1) * class_count,
            ).reshape(graph.leaf_count + 1, class_count)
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
                soil_class - SOIL_OFFSET: float(node_counts[soil_class] * area)
                for soil_class in range(SOIL_OFFSET + 1, SEWERED_HOUSE)
                if node_counts[soil_class]
            },
            unknown_area_m2=float(node_counts[UNKNOWN] * area),
            sewered_house_area_m2=float(node_counts[SEWERED_HOUSE] * area),
            sewered_street_area_m2=float(node_counts[SEWERED_STREET] * area),
        )
    return replace(
        depressions,
        watersheds=tuple(
            replace(watershed, surface_areas=areas[watershed.watershed_id])
            for watershed in depressions.watersheds
        ),
        capacity_graph=replace(
            graph, nodes=tuple(
                replace(node, surface_areas=areas[node.node_id]) for node in graph.nodes
            ),
        ),
    )
