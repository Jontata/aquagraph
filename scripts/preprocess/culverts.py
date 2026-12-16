"""Burn GeoDanmark `dhmlinje` hydrological correction lines into the elevation grid."""

from pathlib import Path

import geopandas as gpd
import numpy as np
from numpy.typing import NDArray
from pyogrio import read_info
from pyogrio.errors import DataLayerError
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.warp import transform_bounds
from shapely import get_coordinates

_LAYER = "dhmlinje"
_SAMPLE_CELL_FRACTION = 0.25


def _read_culverts(
    land_cover: str | Path,
    bounds: tuple[float, float, float, float],
    crs: CRS,
) -> gpd.GeoSeries:
    try:
        info = read_info(land_cover, layer=_LAYER)
    except DataLayerError as error:
        raise ValueError(
            f"{land_cover}: missing '{_LAYER}' layer. Set burn_culverts=False to skip it."
        ) from error
    if info["crs"] is None:
        raise ValueError(f"{land_cover}: '{_LAYER}' needs a CRS.")

    # A bbox filter cannot return null or empty geometries.
    geometry = '"' + info["geometry_name"].replace('"', '""') + '"'
    empty = gpd.read_file(
        land_cover, layer=_LAYER, columns=[], rows=1, engine="pyogrio",
        where=f"{geometry} IS NULL OR ST_IsEmpty({geometry})",
    )
    bounds = transform_bounds(crs, info["crs"], *bounds)
    lines = gpd.read_file(land_cover, layer=_LAYER, columns=[], bbox=bounds, engine="pyogrio")
    if (
        not empty.empty or lines.geometry.isna().any() or lines.geometry.is_empty.any()
        or not lines.geometry.is_valid.all()
        or not lines.geom_type.isin(["LineString", "MultiLineString"]).all()
    ):
        raise ValueError(f"{land_cover}: '{_LAYER}' geometries must be valid, nonempty lines.")
    if not np.isfinite(get_coordinates(lines.geometry, include_z=True)[:, 2]).all():
        raise ValueError(f"{land_cover}: '{_LAYER}' line vertices must have finite Z elevations.")
    projected = lines.geometry.to_crs(crs)
    if not np.isfinite(get_coordinates(projected)).all():
        raise ValueError(f"{land_cover}: '{_LAYER}' contains invalid coordinates in the grid CRS.")
    return projected


def _grid_crossings(start: float, end: float) -> NDArray[np.float64]:
    if start == end:
        return np.empty(0)
    edges = np.arange(np.floor(min(start, end)) + 1, np.ceil(max(start, end)))
    return (edges - start) / (end - start)


def _burn_segment(
    elevation: NDArray[np.floating],
    start: NDArray[np.float64],
    end: NDArray[np.float64],
    steps: int,
) -> bool:
    fractions = np.unique(np.concatenate((
        np.linspace(0, 1, steps + 1),
        _grid_crossings(start[0], end[0]),
        _grid_crossings(start[1], end[1]),
    )))
    # Sample inside each interval, including cells clipped near a grid corner.
    fractions = np.concatenate((fractions, (fractions[:-1] + fractions[1:]) / 2))
    cols, rows, targets = start[:, None] + (end - start)[:, None] * fractions
    height, width = elevation.shape
    inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    indices = rows[inside].astype(np.intp), cols[inside].astype(np.intp)
    np.minimum.at(elevation, indices, targets[inside])
    return bool(inside.any())


def burn_culverts(
    elevation: NDArray[np.floating],
    land_cover: str | Path,
    *,
    transform: Affine,
    crs: CRS,
) -> int:
    """Lower grid cells in place and count line features touching the grid.

    Vertex Z values are interpolated along each segment. Existing lower heights
    and NaNs are preserved. Each feature counts once, even if it lowers no cells.
    """
    if crs is None:
        raise ValueError("The elevation grid needs a CRS to burn culverts.")
    height, width = elevation.shape
    corners = ((0, 0), (width, 0), (0, height), (width, height))
    xs, ys = zip(*(transform * point for point in corners))
    lines = _read_culverts(land_cover, (min(xs), min(ys), max(xs), max(ys)), crs)
    spacing = _SAMPLE_CELL_FRACTION * min(
        np.hypot(transform.a, transform.d), np.hypot(transform.b, transform.e),
    )
    inverse = ~transform
    count = 0
    for line in lines:
        touched = False
        parts = line.geoms if line.geom_type == "MultiLineString" else (line,)
        for part in parts:
            vertices = np.asarray(part.coords)
            cols, rows = inverse * (vertices[:, 0], vertices[:, 1])
            pixel_vertices = np.column_stack((cols, rows, vertices[:, 2]))
            lengths = np.linalg.norm(np.diff(vertices[:, :2], axis=0), axis=1)
            steps = np.maximum(1, np.ceil(lengths / spacing).astype(np.intp))
            for start, end, intervals in zip(pixel_vertices[:-1], pixel_vertices[1:], steps):
                touched |= _burn_segment(elevation, start, end, intervals)
        count += touched
    return count
