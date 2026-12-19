"""Paved ground from GeoDanmark's colour-infrared orthophoto, classified once into a GeoPackage.

A cell of the DEM's size is paved where near-infrared < red and blue > red after a 3 x 3 majority filter, inside
GeoDanmark built-up areas and outside railways, lakes, woods, scrub, heath and wetlands. Rebuild the file after
refetching the orthophoto or GeoDanmark (`python scripts/preprocess paved`); nothing checks that it is current.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from numpy.typing import NDArray
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.enums import ColorInterp, Resampling
from rasterio.features import rasterize, shapes
from rasterio.transform import array_bounds
from rasterio.windows import Window
from shapely.geometry import box, shape

from preprocess.common import Bounds, read_clipped

RED, BLUE, NEAR_INFRARED = 1, 3, 4
BUILT_UP_LAYERS = ("lavbebyggelse", "erhverv", "tekniskareal", "omraadepolygon")
EXCLUDED_LAYERS = ("soe", "skov", "kratbevoksning", "hede", "vaadomraade")
RAILWAY_LAYER = "jernbane"
RAILWAY_HALF_WIDTH_M = 4.0
MAJORITY_OF_NINE = 5
BLOCK_CELLS = 2048
TILE_CELLS = 512  # the core's rasterization tile: no polygon is rasterized whole in many tiles
GRID_TOLERANCE = 1e-6
GDAL_CACHE_MB = 512  # each block is read once; the default cache took minutes to free on close
PAVED_LAYER, EXTENT_LAYER = "paved", "extent"
CELL_SIZE_M = 0.4


def write_paved_layer(
    orthophoto: str | Path, geodanmark: str | Path, output: str | Path, *, cell_size_m: float = CELL_SIZE_M,
) -> None:
    """Classify the whole image; write its paved polygons and the classified extent to a new GeoPackage."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    paved, extent = classify_paved(orthophoto, geodanmark, cell_size_m)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f"{output.stem}.part{output.suffix}")  # GDAL wants the .gpkg extension
    try:
        paved.to_file(partial, layer=PAVED_LAYER, driver="GPKG")
        extent.to_file(partial, layer=EXTENT_LAYER, driver="GPKG")
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)


def read_paved_layer(path: str | Path, bounds: Bounds, crs: CRS) -> gpd.GeoDataFrame:
    """The polygons of a written paved layer that reach into bounds (terrain CRS); raises outside its extent."""
    extent = read_clipped(path, layer=EXTENT_LAYER, columns=[], bounds=bounds, crs=crs)
    if extent.empty or not extent.union_all().covers(box(*bounds)):
        raise ValueError(f"{Path(path).name} was not classified over the bounds {bounds}.")
    return read_clipped(path, layer=PAVED_LAYER, columns=[], bounds=bounds, crs=crs)


def classify_paved(
    orthophoto: str | Path, geodanmark: str | Path, cell_size_m: float,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Paved polygons over every whole cell of the image, and that extent as one polygon (image CRS)."""
    with rasterio.Env(GDAL_CACHEMAX=GDAL_CACHE_MB), rasterio.open(orthophoto) as image:
        factor = _check_image(image, cell_size_m)
        cells = (image.height // factor, image.width // factor)
        grid = image.transform * Affine.scale(factor)
        crs, area = image.crs, box(*array_bounds(*cells, grid))
        built_up = _layers(geodanmark, BUILT_UP_LAYERS, area.bounds, crs)
        excluded = pd.concat([
            _layers(geodanmark, EXCLUDED_LAYERS, area.bounds, crs),
            _railways(geodanmark, area.bounds, crs),
        ], ignore_index=True)
        polygons = []
        for row in range(0, cells[0], BLOCK_CELLS):
            for col in range(0, cells[1], BLOCK_CELLS):
                block = Window(col, row, min(BLOCK_CELLS, cells[1] - col), min(BLOCK_CELLS, cells[0] - row))
                transform = grid * Affine.translation(col, row)
                block_shape = (int(block.height), int(block.width))
                region = box(*array_bounds(*block_shape, transform))
                paved = _majority(_paved_colour(image, block, cells, factor))
                paved &= _coverage(built_up, region, transform, block_shape)
                paved &= ~_coverage(excluded, region, transform, block_shape)
                polygons += _polygons(paved, transform)
    return gpd.GeoDataFrame(geometry=polygons, crs=crs), gpd.GeoDataFrame(geometry=[area], crs=crs)


def _polygons(paved: NDArray[np.bool_], transform: Affine) -> list:
    """Paved cells of a block as polygons, cut on the TILE_CELLS grid."""
    polygons = []
    for row in range(0, paved.shape[0], TILE_CELLS):
        for col in range(0, paved.shape[1], TILE_CELLS):
            tile = np.ascontiguousarray(paved[row:row + TILE_CELLS, col:col + TILE_CELLS])
            tile_transform = transform * Affine.translation(col, row)
            polygons += [
                shape(geometry)
                for geometry, _ in shapes(tile.view(np.uint8), mask=tile, transform=tile_transform, connectivity=4)
            ]
    return polygons


def _check_image(image: rasterio.io.DatasetReader, cell_size_m: float) -> int:
    name = Path(image.name).name
    if image.count != 4 or set(image.dtypes) != {"uint8"}:
        raise ValueError(f"{name}: expected four uint8 bands (red, green, blue, near-infrared).")
    if image.colorinterp[:3] != (ColorInterp.red, ColorInterp.green, ColorInterp.blue):
        raise ValueError(f"{name}: bands 1-3 must be red, green and blue, got {image.colorinterp[:3]}.")
    if image.crs is None or not image.crs.is_projected:
        raise ValueError(f"{name}: needs a projected CRS, got {image.crs}.")
    transform = image.transform
    if transform.b or transform.d or transform.a != -transform.e:
        raise ValueError(f"{name}: expected a north-up grid with square pixels.")
    factor = cell_size_m / transform.a
    if round(factor) < 1 or abs(factor - round(factor)) > GRID_TOLERANCE:
        raise ValueError(f"{name}: cell size {cell_size_m} m is not a whole number of {transform.a} m pixels.")
    return round(factor)


def _paved_colour(image, block: Window, cells: tuple[int, int], factor: int) -> NDArray[np.bool_]:
    """The colour test on the block plus a one-cell halo (False outside the image) for the majority filter."""
    halo = Window(block.col_off - 1, block.row_off - 1, block.width + 2, block.height + 2)
    inside = halo.intersection(Window(0, 0, cells[1], cells[0]))
    red, blue, near_infrared = image.read(
        (RED, BLUE, NEAR_INFRARED),
        window=Window(inside.col_off * factor, inside.row_off * factor, inside.width * factor, inside.height * factor),
        out_shape=(3, int(inside.height), int(inside.width)), resampling=Resampling.average,
    )
    hit = np.zeros((int(halo.height), int(halo.width)), dtype=bool)
    row, col = int(inside.row_off - halo.row_off), int(inside.col_off - halo.col_off)
    hit[row:row + int(inside.height), col:col + int(inside.width)] = (near_infrared < red) & (blue > red)
    return hit


def _majority(hit: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """3 x 3 majority of a grid with a one-cell halo; returns the grid without the halo."""
    votes = hit.view(np.uint8)
    rows = votes[:, :-2] + votes[:, 1:-1] + votes[:, 2:]
    return rows[:-2] + rows[1:-1] + rows[2:] >= MAJORITY_OF_NINE


def _layers(path, layers, bounds, crs) -> gpd.GeoDataFrame:
    return pd.concat(
        [read_clipped(path, layer=layer, columns=[], bounds=bounds, crs=crs) for layer in layers],
        ignore_index=True,
    )


def _railways(path, bounds, crs) -> gpd.GeoDataFrame:
    left, bottom, right, top = bounds
    margin = RAILWAY_HALF_WIDTH_M
    lines = read_clipped(
        path, layer=RAILWAY_LAYER, columns=[], bounds=(left - margin, bottom - margin, right + margin, top + margin),
        crs=crs,
    )
    return gpd.GeoDataFrame(geometry=lines.buffer(RAILWAY_HALF_WIDTH_M), crs=crs)


def _coverage(frame: gpd.GeoDataFrame, region, transform: Affine, out_shape) -> NDArray[np.bool_]:
    clipped = frame.geometry.iloc[frame.sindex.query(region, predicate="intersects")].clip_by_rect(*region.bounds)
    clipped = clipped[~clipped.is_empty]
    if clipped.empty:
        return np.zeros(out_shape, dtype=bool)
    return rasterize(
        ((geometry, 1) for geometry in clipped), out_shape=out_shape, transform=transform, dtype="uint8",
    ).view(bool)
