"""Lower the elevation grid where water passes under roads, railways and buildings.

`dhmlinje` lines cut a two-cell groove at their interpolated Z. `dhmhestesko` horseshoes carry the grid profile
under their crossbar (middle segment) across the area they enclose. Stream stretches the grid still dams near a
road, railway or adaptation object get a groove at the stream's Z. Listed underpasses that no object opens get
a groove at their floor height. Cells are only lowered; NaN stays.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
from numpy.typing import NDArray
from pyogrio import read_info
from pyogrio.errors import DataLayerError
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.warp import transform_bounds
from shapely import STRtree, contains_xy, get_coordinates, line_interpolate_point
from shapely.geometry import LineString, Polygon, box

from preprocess.common import Bounds

_LINES = "dhmlinje"
_HORSESHOES = "dhmhestesko"
_USE_COLUMN = "brugesHer"
_HEIGHT_COLUMN = "kote"
_RAINFALL_USES = {"Generel", "Regn", "DHMfix"}
_SEA_LEVEL_USE = "Havstigning"
_HORSESHOE_VERTICES = 4
_GROOVE_HALF_WIDTH_CELLS = 1.0
_SAMPLE_CELL_FRACTION = 0.25
_STREAMS = "vandloebsmidte"
_LAKE = "Gennem sø"
_STREAM_ANCHORS = ("vejmidte", "jernbane")
_STREAM_RISE_M = 0.5
_STREAM_MAX_RUN_M = 60
_STREAM_NEAR_M = 20
_STREAM_MARGIN_M = 1.0
_STREAM_STEP_M = 0.4
_NO_HEIGHT_Z = -999
# Underpasses the height data closes: (start, end) in EPSG:25832, floor height m, width m.
_BLOCKED_PASSAGES = (
    (((551499.5, 6305134.0), (551511.0, 6305136.2)), 14.5, 2.0),
)
_PASSAGE_CRS = "EPSG:25832"


def _rainfall_objects(frame: gpd.GeoDataFrame, land_cover: str | Path, layer: str) -> gpd.GeoDataFrame:
    uses = frame[_USE_COLUMN]
    unknown = set(uses[~uses.isin(_RAINFALL_USES | {_SEA_LEVEL_USE})].astype(str))
    if unknown:
        raise ValueError(f"{land_cover}: '{layer}' has unmapped {_USE_COLUMN} values {sorted(unknown)}.")
    frame = frame[uses != _SEA_LEVEL_USE]
    if _HEIGHT_COLUMN in frame and frame[_HEIGHT_COLUMN].notna().any():
        raise ValueError(f"{land_cover}: '{layer}' {_HEIGHT_COLUMN} height overrides are not supported.")
    return frame


def _read_layer(
    land_cover: str | Path,
    layer: str,
    bounds: Bounds,
    crs: CRS,
    *,
    is_required: bool,
) -> gpd.GeoSeries:
    try:
        info = read_info(land_cover, layer=layer)
    except DataLayerError as error:
        if not is_required:
            return gpd.GeoSeries([], crs=crs)
        raise ValueError(
            f"{land_cover}: missing '{layer}' layer. Set burn_culverts=False to skip it."
        ) from error
    if info["crs"] is None:
        raise ValueError(f"{land_cover}: '{layer}' needs a CRS.")
    fields = list(info["fields"])
    if _USE_COLUMN not in fields:
        raise ValueError(f"{land_cover}: '{layer}' needs a '{_USE_COLUMN}' column.")

    # A bbox filter cannot return null or empty geometries.
    geometry = '"' + info["geometry_name"].replace('"', '""') + '"'
    empty = gpd.read_file(
        land_cover, layer=layer, columns=[], rows=1, engine="pyogrio",
        where=f"{geometry} IS NULL OR ST_IsEmpty({geometry})",
    )
    bounds = transform_bounds(crs, info["crs"], *bounds)
    columns = [name for name in (_USE_COLUMN, _HEIGHT_COLUMN) if name in fields]
    frame = gpd.read_file(land_cover, layer=layer, columns=columns, bbox=bounds, engine="pyogrio")
    lines = frame.geometry
    if (
        not empty.empty or lines.isna().any() or lines.is_empty.any()
        or not lines.is_valid.all()
        or not lines.geom_type.isin(["LineString", "MultiLineString"]).all()
    ):
        raise ValueError(f"{land_cover}: '{layer}' geometries must be valid, nonempty lines.")
    if not np.isfinite(get_coordinates(lines, include_z=True)[:, 2]).all():
        raise ValueError(f"{land_cover}: '{layer}' line vertices must have finite Z elevations.")
    projected = _rainfall_objects(frame, land_cover, layer).geometry.to_crs(crs)
    if not np.isfinite(get_coordinates(projected)).all():
        raise ValueError(f"{land_cover}: '{layer}' contains invalid coordinates in the grid CRS.")
    return projected


def _window(elevation: NDArray[np.floating], cols: NDArray, rows: NDArray, margin: float):
    height, width = elevation.shape
    row_start = max(0, int(np.floor(rows.min() - margin)))
    row_stop = min(height, int(np.ceil(rows.max() + margin)))
    col_start = max(0, int(np.floor(cols.min() - margin)))
    col_stop = min(width, int(np.ceil(cols.max() + margin)))
    if row_start >= row_stop or col_start >= col_stop:
        return None
    centre_rows, centre_cols = np.mgrid[row_start:row_stop, col_start:col_stop] + 0.5
    return elevation[row_start:row_stop, col_start:col_stop], centre_cols, centre_rows


def _lower(view: NDArray[np.floating], cells: NDArray[np.bool_], targets: NDArray[np.float64]) -> None:
    cells = cells & ~np.isnan(view)
    view[cells] = np.minimum(view[cells], targets[cells])


def _along(start: NDArray, end: NDArray, cols: NDArray, rows: NDArray) -> NDArray[np.float64]:
    """Clamped position of each point projected onto the segment, 0 at start and 1 at end."""
    direction = end - start
    length_squared = direction @ direction
    if length_squared == 0:
        return np.zeros_like(cols)
    return np.clip(((cols - start[0]) * direction[0] + (rows - start[1]) * direction[1]) / length_squared, 0, 1)


def _burn_groove(
    elevation: NDArray[np.floating],
    start: NDArray,
    end: NDArray,
    half_width: float = _GROOVE_HALF_WIDTH_CELLS,
) -> bool:
    window = _window(elevation, np.array([start[0], end[0]]), np.array([start[1], end[1]]), half_width)
    if window is None:
        return False
    view, cols, rows = window
    position = _along(start[:2], end[:2], cols, rows)
    offset_cols = cols - (start[0] + position * (end[0] - start[0]))
    offset_rows = rows - (start[1] + position * (end[1] - start[1]))
    in_groove = np.hypot(offset_cols, offset_rows) <= half_width
    _lower(view, in_groove, start[2] + position * (end[2] - start[2]))
    return bool(in_groove.any())


def _burn_polyline(
    elevation: NDArray[np.floating],
    vertices: NDArray[np.float64],
    half_width: float = _GROOVE_HALF_WIDTH_CELLS,
) -> bool:
    touched = [_burn_groove(elevation, start, end, half_width) for start, end in zip(vertices[:-1], vertices[1:])]
    return any(touched)


def _sample(elevation: NDArray[np.floating], cols: NDArray, rows: NDArray) -> NDArray[np.float64]:
    height, width = elevation.shape
    on_grid = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    heights = np.full(cols.shape, np.nan)
    heights[on_grid] = elevation[rows[on_grid].astype(np.intp), cols[on_grid].astype(np.intp)]
    return heights


def _crossbar_profile(
    elevation: NDArray[np.floating],
    start: NDArray,
    end: NDArray,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    steps = max(1, int(np.ceil(np.hypot(*(end - start)) / _SAMPLE_CELL_FRACTION)))
    positions = np.linspace(0, 1, steps + 1)
    cols, rows = start[:, None] + (end - start)[:, None] * positions
    heights = _sample(elevation, cols, rows)
    valid = ~np.isnan(heights)
    return positions[valid], heights[valid]


def _horseshoe_polygon(line, land_cover: str | Path) -> NDArray[np.float64]:
    vertices = get_coordinates(line)
    if line.geom_type != "LineString" or len(vertices) != _HORSESHOE_VERTICES:
        raise ValueError(f"{land_cover}: '{_HORSESHOES}' features must be lines with {_HORSESHOE_VERTICES} vertices.")
    polygon = Polygon(vertices)
    if not polygon.is_valid or polygon.area == 0:
        raise ValueError(f"{land_cover}: '{_HORSESHOES}' features must enclose a simple, nonempty area.")
    return vertices


def _burn_horseshoe(
    elevation: NDArray[np.floating],
    vertices: NDArray[np.float64],
    profile: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> bool:
    window = _window(elevation, vertices[:, 0], vertices[:, 1], 0)
    if window is None:
        return False
    view, cols, rows = window
    inside = contains_xy(Polygon(vertices), cols, rows)
    positions, heights = profile
    if len(positions) == 0:
        return bool(inside.any())
    targets = np.interp(_along(vertices[1], vertices[2], cols, rows), positions, heights)
    _lower(view, inside, targets)
    return bool(inside.any())


def _optional_layer(land_cover: str | Path, layer: str, bounds: Bounds, crs: CRS) -> gpd.GeoDataFrame:
    try:
        frame = gpd.read_file(land_cover, layer=layer, bbox=gpd.GeoSeries([box(*bounds)], crs=crs), engine="pyogrio")
    except DataLayerError:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    return frame.to_crs(crs)


def _dammed_stream_runs(
    elevation: NDArray[np.floating],
    streams: gpd.GeoDataFrame,
    anchors: list,
    transform: Affine,
) -> list[NDArray[np.float64]]:
    if streams.empty:
        return []
    tree = STRtree(anchors)
    inverse = ~transform
    margin = int(_STREAM_MARGIN_M / _STREAM_STEP_M)
    runs = []
    for line in streams.geometry[streams.vandloebstype != _LAKE]:
        if get_coordinates(line, include_z=True)[:, 2].min() <= _NO_HEIGHT_Z:
            continue
        samples = get_coordinates(line_interpolate_point(line, np.arange(0, line.length, _STREAM_STEP_M)),
                                  include_z=True)
        ground = _sample(elevation, *(inverse * (samples[:, 0], samples[:, 1])))
        dammed = (ground - samples[:, 2] > _STREAM_RISE_M).astype(np.int8)
        edges = np.flatnonzero(np.diff(np.r_[0, dammed, 0]))
        for start, stop in zip(edges[::2], edges[1::2]):
            run = samples[max(0, start - margin):stop + margin]
            if (stop - start) * _STREAM_STEP_M > _STREAM_MAX_RUN_M or len(run) < 2:
                continue
            if tree.query(LineString(run[:, :2]), predicate="dwithin", distance=_STREAM_NEAR_M).size:
                runs.append(run)
    return runs


def burn_culverts(
    elevation: NDArray[np.floating],
    land_cover: str | Path,
    *,
    transform: Affine,
    crs: CRS,
) -> int:
    """Lower grid cells in place and count adaptation features and listed underpasses touching the grid.

    Horseshoe profiles are sampled before any cell is lowered, so the result does not depend on
    feature order. Each feature counts once, even if it lowers no cells.
    """
    if crs is None:
        raise ValueError("The elevation grid needs a CRS to burn culverts.")
    height, width = elevation.shape
    corners = ((0, 0), (width, 0), (0, height), (width, height))
    xs, ys = zip(*(transform * point for point in corners))
    bounds = (min(xs), min(ys), max(xs), max(ys))
    lines = _read_layer(land_cover, _LINES, bounds, crs, is_required=True)
    horseshoes = _read_layer(land_cover, _HORSESHOES, bounds, crs, is_required=False)
    inverse = ~transform

    def to_pixels(vertices: NDArray[np.float64]) -> NDArray[np.float64]:
        cols, rows = inverse * (vertices[:, 0], vertices[:, 1])
        return np.column_stack((cols, rows, *vertices[:, 2:].T))

    shoes = [to_pixels(_horseshoe_polygon(line, land_cover)) for line in horseshoes]
    profiles = [_crossbar_profile(elevation, shoe[1], shoe[2]) for shoe in shoes]
    count = sum(_burn_horseshoe(elevation, shoe, profile) for shoe, profile in zip(shoes, profiles))
    for line in lines:
        parts = line.geoms if line.geom_type == "MultiLineString" else (line,)
        count += any([_burn_polyline(elevation, to_pixels(np.asarray(part.coords))) for part in parts])
    for ends, floor_m, width_m in _BLOCKED_PASSAGES:
        passage = gpd.GeoSeries([LineString([(*end, floor_m) for end in ends])], crs=_PASSAGE_CRS).to_crs(crs)
        half_width = max(width_m / 2 / abs(transform.a), _GROOVE_HALF_WIDTH_CELLS)
        count += _burn_polyline(elevation, to_pixels(get_coordinates(passage, include_z=True)), half_width)
    roads = [road for layer in _STREAM_ANCHORS for road in _optional_layer(land_cover, layer, bounds, crs).geometry]
    streams = _optional_layer(land_cover, _STREAMS, bounds, crs)
    for run in _dammed_stream_runs(elevation, streams, [*lines, *horseshoes, *roads], transform):
        count += _burn_polyline(elevation, to_pixels(run))
    return count
