"""Stream crossings of roads and railways that a DEM still dams, ranked by the stream length draining through them.

The barrier is how far water must rise above the higher end of the stream, REACH_M either side of the crossing, to
pass through a corridor CORRIDOR_M wide on each side.
"""

import heapq
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from numpy.typing import NDArray
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from shapely import force_2d, get_coordinates, line_locate_point
from shapely.geometry import Point, box
from shapely.ops import linemerge, substring


REACH_M = 20
CORRIDOR_M = 6
END_M = 3
OPEN_M = 0.5
NEAR_M = 10
DEDUPE_M = 5
FLAT_M = 0.05
NO_HEIGHT_Z = -999
NODE_DECIMALS = 1
LAKE = "Gennem sø"
CROSSERS = ("vejmidte", "jernbane")
ADAPTATION_LAYERS = ("dhmlinje", "dhmhestesko")
NEIGHBOURS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]


def _node(xy: NDArray) -> tuple[float, float]:
    return round(float(xy[0]), NODE_DECIMALS), round(float(xy[1]), NODE_DECIMALS)


def upstream_km(streams: gpd.GeoDataFrame) -> NDArray[np.float64]:
    """Length of each segment plus every segment that drains into it, in km."""
    incoming = defaultdict(list)
    starts = []
    for line, direction in zip(streams.geometry, streams.faldretning):
        coords = get_coordinates(line, include_z=True)
        start, end = coords[0], coords[-1]
        rises = end[2] - start[2] if min(start[2], end[2]) > NO_HEIGHT_Z else 0.0
        is_reversed = rises > FLAT_M or (abs(rises) <= FLAT_M and direction != "Samme")
        if is_reversed:
            start, end = end, start
        incoming[_node(end)].append((_node(start), line.length))
        starts.append(_node(start))
    totals = {}

    def drained_into(node) -> float:
        if node not in totals:
            seen, stack, total = {node}, [node], 0.0
            while stack:
                for source, length in incoming[stack.pop()]:
                    total += length
                    if source not in seen:
                        seen.add(source)
                        stack.append(source)
            totals[node] = total
        return totals[node]

    return np.array([(drained_into(start) + line.length) / 1000 for start, line in zip(starts, streams.geometry)])


def barrier_m(z: NDArray[np.float64], inside: NDArray[np.bool_], source: NDArray[np.bool_],
              target: NDArray[np.bool_]) -> float:
    """Rise above the higher end needed to connect source to target through inside cells (8-neighbour)."""
    levels = np.full(z.shape, np.inf)
    heap = [(z[cell], cell) for cell in zip(*np.nonzero(source))]
    for level, cell in heap:
        levels[cell] = level
    heapq.heapify(heap)
    while heap:
        level, (row, col) = heapq.heappop(heap)
        if target[row, col]:
            return float(level - max(z[source].min(), z[target].min()))
        if level > levels[row, col]:
            continue
        for dr, dc in NEIGHBOURS:
            r, c = row + dr, col + dc
            if 0 <= r < z.shape[0] and 0 <= c < z.shape[1] and inside[r, c]:
                reach = max(level, z[r, c])
                if reach < levels[r, c]:
                    levels[r, c] = reach
                    heapq.heappush(heap, (reach, (r, c)))
    return float("inf")


def _adaptation_objects(geodanmark: str | Path, bounds) -> gpd.GeoDataFrame:
    frames = [gpd.read_file(geodanmark, layer=layer, columns=["id_lokalId"], bbox=bounds, engine="pyogrio")
              .assign(layer=layer) for layer in ADAPTATION_LAYERS]
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)


def check_crossings(dem_path: str | Path, geodanmark: str | Path) -> pd.DataFrame:
    with rasterio.open(dem_path) as dem:
        crs, area = dem.crs, box(*dem.bounds).buffer(-REACH_M - END_M)
        streams = gpd.read_file(geodanmark, layer="vandloebsmidte", engine="pyogrio").to_crs(crs)
        streams["upstream_km"] = upstream_km(streams)
        streams = streams[(streams.vandloebstype != LAKE) & streams.intersects(area)]
        crossers = pd.concat([
            gpd.read_file(geodanmark, layer=layer, bbox=area.bounds, engine="pyogrio").to_crs(crs).assign(crosses=layer)
            for layer in CROSSERS
        ])
        objects = _adaptation_objects(geodanmark, area.bounds).to_crs(crs)
        merged = linemerge(list(force_2d(streams.geometry)))
        rows, done = [], []
        for line in getattr(merged, "geoms", [merged]):
            touching = crossers[crossers.intersects(line)]
            for crosses, road in zip(touching["crosses"], touching.geometry):
                hits = line.intersection(road)
                for point in getattr(hits, "geoms", [hits]):
                    if point.geom_type != "Point" or not area.contains(point):
                        continue
                    if any(point.distance(other) < DEDUPE_M for other in done):
                        continue
                    done.append(point)
                    rows.append(_crossing_row(dem, line, point, crosses, streams, objects))
    return pd.DataFrame([row for row in rows if row is not None])


def _crossing_row(dem, line, point: Point, crosses: str, streams, objects) -> dict | None:
    along = line_locate_point(line, point)
    start, stop = max(0.0, along - REACH_M), min(line.length, along + REACH_M)
    if stop - start < REACH_M:
        return None
    reach = substring(line, start, stop)
    corridor = reach.buffer(CORRIDOR_M)
    window = from_bounds(*corridor.bounds, dem.transform).round_offsets().round_lengths()
    transform = dem.window_transform(window)
    z = dem.read(1, window=window, boundless=True, fill_value=np.nan).astype(np.float64)
    inside = ~geometry_mask([corridor], z.shape, transform) & np.isfinite(z)
    ends = [~geometry_mask([Point(end).buffer(END_M)], z.shape, transform) & inside
            for end in (reach.coords[0], reach.coords[-1])]
    if not all(end.any() for end in ends):
        return None
    stream = streams.iloc[int(streams.distance(point).argmin())]
    near = objects[objects.distance(point) <= NEAR_M]
    barrier = barrier_m(np.where(inside, z, np.inf), inside, *ends)
    return dict(
        x=round(point.x, 1), y=round(point.y, 1), crosses=crosses, stream=stream.id_lokalId,
        stream_type=stream.vandloebstype, upstream_km=round(float(stream.upstream_km), 2),
        barrier_m=round(barrier, 2), is_open=barrier <= OPEN_M,
        adaptation=",".join(f"{layer}:{ident}" for layer, ident in zip(near.layer, near.id_lokalId)),
    )
