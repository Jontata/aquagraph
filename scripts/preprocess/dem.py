"""Finished DEM: roof heights merged in, then GeoDanmark culverts, bridges and dammed streams burned in."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import geometry_window
from shapely.geometry import box

from preprocess.common import Bounds
from preprocess.culverts import burn_culverts as burn_culvert_lines
from preprocess.elevation import merge_terrain_surface

TILE_SIZE = 512


def cut_path(dem_path: str | Path) -> Path:
    dem_path = Path(dem_path)
    return dem_path.with_name(dem_path.stem + "_cut.tif")


def write_dem(
    terrain_path: str | Path,
    surface_path: str | Path,
    land_cover: str | Path,
    output_path: str | Path,
    *,
    bounds: Bounds | None = None,
    burn_culverts: bool = True,
) -> None:
    """Write a tiled float32 DEM (NaN nodata) over the terrain grid cells selected by bounds.

    The `dhmlinje` layer is required unless burn_culverts is False; `dhmhestesko` is used when present.
    With burn_culverts, the depth each cell was lowered is written to cut_path(output_path) as well.
    """
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    with rasterio.open(terrain_path) as terrain:
        window = geometry_window(terrain, [box(*bounds)]) if bounds is not None else None
        transform = terrain.window_transform(window) if window is not None else terrain.transform
        crs = terrain.crs
        profile = terrain.profile
    elevation = merge_terrain_surface(terrain_path, surface_path, land_cover, window=window)
    if burn_culverts:
        merged = elevation.copy()  # ponytail: doubles grid memory
        burn_culvert_lines(elevation, land_cover, transform=transform, crs=crs)
    profile.update(
        driver="GTiff", count=1, dtype="float32", nodata=np.nan,
        width=elevation.shape[1], height=elevation.shape[0], transform=transform,
        tiled=True, blockxsize=TILE_SIZE, blockysize=TILE_SIZE,
        compress="deflate", predictor=3, BIGTIFF="IF_SAFER",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if burn_culverts:
        _write(cut_path(output_path), merged - elevation, profile)
    _write(output_path, elevation, profile)


def _write(path: Path, values: np.ndarray, profile: dict) -> None:
    partial = path.with_name(path.name + ".part")
    try:
        with rasterio.open(partial, "w", **profile) as target:
            target.scales = (1.0,)
            target.offsets = (0.0,)
            target.write(values, 1)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
