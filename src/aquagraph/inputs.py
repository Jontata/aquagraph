"""Validated model-semantic inputs: a finished DEM path and normalized vector layers."""

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS

_POLYGONS = ("Polygon", "MultiPolygon")
_LINES = ("LineString", "MultiLineString")


@dataclass(frozen=True)
class LandscapeInputs:
    """Inputs for landscape preparation; frames are validated once and never copied.

    The terrain stays a path; construction reads only its header. Vector layers
    must share the terrain CRS and hold valid, nonempty geometries. Layers may
    be empty; soil, sewered and paved may be absent (uncovered ground stays unknown).
    Soil carries an open soil_class label; the runoff config gives each label a curve number.
    """

    terrain: Path
    buildings: gpd.GeoDataFrame
    roads: gpd.GeoDataFrame
    soil: gpd.GeoDataFrame | None = None
    sewered: gpd.GeoDataFrame | None = None
    paved: gpd.GeoDataFrame | None = None

    def __post_init__(self):
        object.__setattr__(self, "terrain", Path(self.terrain))
        crs = _terrain_crs(self.terrain)
        _check_layer("buildings", self.buildings, crs, _POLYGONS)
        _check_layer("roads", self.roads, crs, _LINES, columns=("width_m",))
        _check_road_widths(self.roads["width_m"])
        if self.soil is not None:
            _check_layer("soil", self.soil, crs, _POLYGONS, columns=("soil_class",))
            labels = self.soil["soil_class"]
            if not labels.map(lambda label: isinstance(label, str) and label != "").all():
                raise ValueError("soil: soil_class must be a nonempty string.")
        if self.sewered is not None:
            _check_layer("sewered", self.sewered, crs, _POLYGONS)
        if self.paved is not None:
            _check_layer("paved", self.paved, crs, _POLYGONS)


def _terrain_crs(path: Path) -> CRS:
    try:
        terrain = rasterio.open(path)
    except rasterio.RasterioIOError as error:
        raise ValueError(f"terrain: cannot open {path}: {error}") from error
    with terrain:
        if terrain.driver != "GTiff" or not terrain.profile.get("tiled"):
            raise ValueError(f"terrain: {path} must be a tiled GeoTIFF.")
        if terrain.count != 1:
            raise ValueError(f"terrain: {path} must have exactly one band.")
        if terrain.nodata is None:
            raise ValueError(f"terrain: {path} needs an explicit nodata value.")
        crs = terrain.crs
    if crs is None or not crs.is_projected or crs.linear_units_factor[1] != 1.0:
        raise ValueError(f"terrain: {path} must use a projected CRS with metre units.")
    return crs


def _check_layer(
    name: str,
    frame: object,
    crs: CRS,
    geometry_types: tuple[str, ...],
    columns: tuple[str, ...] = (),
) -> None:
    if not isinstance(frame, gpd.GeoDataFrame):
        raise ValueError(f"{name}: expected a GeoDataFrame, got {type(frame).__name__}.")
    if frame.crs is None or frame.crs != crs.to_wkt():
        raise ValueError(f"{name}: CRS must equal the terrain CRS ({crs}), got {frame.crs}.")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name}: missing required columns {missing}.")
    geometry = frame.geometry
    if geometry.isna().any() or geometry.is_empty.any():
        raise ValueError(f"{name}: geometries must be present and nonempty.")
    if not geometry.geom_type.isin(geometry_types).all():
        raise ValueError(f"{name}: geometries must be {' or '.join(geometry_types)}.")
    if not geometry.is_valid.all():
        raise ValueError(f"{name}: geometries must be valid.")


def _check_road_widths(widths: pd.Series) -> None:
    if not widths.empty and (
        not pd.api.types.is_numeric_dtype(widths) or pd.api.types.is_bool_dtype(widths)
    ):
        raise ValueError("roads: width_m must be numeric.")
    values = widths.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("roads: width_m must be finite and greater than 0.")
