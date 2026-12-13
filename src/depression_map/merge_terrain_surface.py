"""Combine surface elevations inside buildings with terrain everywhere else."""

from collections.abc import Iterator
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.features import rasterize
from rasterio.windows import Window
from shapely.geometry import box


def _read_buildings(
    terrain: rasterio.io.DatasetReader,
    surface: rasterio.io.DatasetReader,
    geodanmark_path: str | Path,
) -> gpd.GeoDataFrame:
    if terrain.crs is None or surface.crs is None:
        raise ValueError("Both elevation rasters need a CRS.")
    if (
        terrain.count != 1 or surface.count != 1
        or terrain.shape != surface.shape
        or terrain.transform != surface.transform
        or terrain.crs != surface.crs
    ):
        raise ValueError("Terrain and surface must be single-band rasters on the same grid and CRS.")
    buildings = gpd.read_file(geodanmark_path, layer="bygning", columns=[])
    if buildings.crs is None:
        raise ValueError("Building footprints need a CRS.")
    if (
        buildings.geometry.isna().any() or buildings.geometry.is_empty.any()
        or not buildings.geometry.is_valid.all()
        or not buildings.geom_type.isin(["Polygon", "MultiPolygon"]).all()
    ):
        raise ValueError("Building footprints must be valid, nonempty polygons.")
    buildings = buildings.to_crs(terrain.crs)
    buildings = buildings.loc[buildings.intersects(box(*terrain.bounds))].copy()
    if buildings.empty:
        raise ValueError("No building footprints overlap the elevation raster.")
    return buildings


def _iter_merged_tiles(
    terrain: rasterio.io.DatasetReader,
    surface: rasterio.io.DatasetReader,
    buildings: gpd.GeoDataFrame,
    region: Window | None = None,
) -> Iterator[tuple[Window, NDArray[np.float32], int, int]]:
    index = buildings.sindex
    region = region or Window(0, 0, terrain.width, terrain.height)
    row_end, col_end = int(region.row_off + region.height), int(region.col_off + region.width)
    for row in range(int(region.row_off), row_end, 512):
        for col in range(int(region.col_off), col_end, 512):
            window = Window(col, row, min(512, col_end - col), min(512, row_end - row))
            heights = terrain.read(1, window=window, masked=True).astype(np.float32)
            heights = heights * terrain.scales[0] + terrain.offsets[0]
            result = heights.filled(np.nan)
            transform = terrain.window_transform(window)
            corners = [
                transform * (x, y)
                for x, y in (
                    (0, 0), (window.width, 0),
                    (0, window.height), (window.width, window.height),
                )
            ]
            xs, ys = zip(*corners)
            candidates = index.query(box(min(xs), min(ys), max(xs), max(ys)), predicate="intersects")
            building_pixels = missing_surface_pixels = 0
            if len(candidates):
                mask = rasterize(
                    ((geometry, 1) for geometry in buildings.geometry.iloc[candidates]),
                    out_shape=result.shape, transform=transform,
                    fill=0, dtype="uint8", all_touched=False,
                ).astype(bool)
                if mask.any():
                    roofs = surface.read(1, window=window, masked=True).astype(np.float32)
                    roofs = roofs * surface.scales[0] + surface.offsets[0]
                    roof_values = roofs.filled(np.nan)
                    result[mask] = roof_values[mask]
                    building_pixels = int(mask.sum())
                    missing_surface_pixels = int(np.count_nonzero(mask & ~np.isfinite(roof_values)))
            yield window, result, building_pixels, missing_surface_pixels


def merge_terrain_surface(
    terrain_path: str | Path,
    surface_path: str | Path,
    geodanmark_path: str | Path,
    *,
    window: Window | None = None,
) -> NDArray[np.float32]:
    """Return a 2-D float32 elevation array on the original raster grid.

    Surface heights are selected at building-footprint pixel centres (no buffer);
    holes and non-building pixels use terrain. NoData becomes NaN, including
    missing surface values inside buildings. Raster scales and offsets are applied.
    The inputs are never modified and no output file is written.

    Both rasters must be single-band and share a grid and CRS. GeoDanmark's
    ``bygning`` polygons are reprojected to that CRS. Missing or invalid inputs
    raise exceptions. The returned array occupies four bytes per raster cell;
    only intermediate reads and building masks are tiled.
    An optional integer-aligned window limits reads and the returned grid.
    """
    with rasterio.open(terrain_path) as terrain, rasterio.open(surface_path) as surface:
        buildings = _read_buildings(terrain, surface, geodanmark_path)
        region = window or Window(0, 0, terrain.width, terrain.height)
        if (
            any(value != int(value) for value in (region.row_off, region.col_off, region.height, region.width))
            or region.width <= 0 or region.height <= 0
            or region.intersection(Window(0, 0, terrain.width, terrain.height)) != region
        ):
            raise ValueError("Window must be integer-aligned and inside the elevation grid.")
        elevation = np.empty((int(region.height), int(region.width)), dtype=np.float32)
        for tile, values, _, _ in _iter_merged_tiles(terrain, surface, buildings, region):
            rows, cols = Window(
                tile.col_off - region.col_off, tile.row_off - region.row_off,
                tile.width, tile.height,
            ).toslices()
            elevation[rows, cols] = values
    return elevation