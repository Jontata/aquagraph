"""Aquagraph inputs from data/, and the town's roads as intervention sites and observation points."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from shapely.geometry import Point, box

from aquagraph import LandscapeInputs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/, for the preprocess adapters
from preprocess.dem import cut_path  # noqa: E402
from preprocess.fvm_soil import HSG_BY_JB, read_soil  # noqa: E402
from preprocess.geodanmark import read_buildings, read_roads  # noqa: E402
from preprocess.orthophoto_paved import read_paved_layer  # noqa: E402
from preprocess.plandata_sewer import read_sewered  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"
OBSERVATION_SPACING_M = 10
TOWN_CENTRE = (550960, 6304250)  # EPSG:25832, the middle of the town's traffic zones


def load_inputs(dem):
    """Landscape inputs for the DEM's extent, the road centrelines, and the grid shrunk by one cell."""
    with rasterio.open(dem) as source:
        bounds, crs, pixel_m = tuple(source.bounds), source.crs, source.res[0]
    geodanmark = DATA / "land_surface/geodanmark.gpkg"
    centrelines = read_roads(geodanmark, bounds, crs)
    inputs = LandscapeInputs(
        dem, read_buildings(geodanmark, bounds, crs), centrelines,
        soil=read_soil(DATA / "land_surface/soil_jb2019.geojson", bounds, crs, HSG_BY_JB),
        sewered=read_sewered(DATA / "drainage/sewer_catchments.geojson", bounds, crs),
        paved=read_paved_layer(DATA / "land_surface/paved.gpkg", bounds, crs),
    )
    return inputs, centrelines, box(*bounds).buffer(-pixel_m)


def focus_roads(centrelines, grid, side_km, centre=TOWN_CENTRE):
    """Centrelines whose middle lies in the square of side_km around centre, clipped to the grid, with their surfaces."""
    focus = Point(centre).buffer(side_km * 500, cap_style="square")
    centrelines = centrelines.loc[centrelines.representative_point().within(focus)]
    surfaces = centrelines.buffer(centrelines.width_m / 2, cap_style="flat").intersection(grid)
    roads = gpd.GeoDataFrame(
        {"centreline": centrelines.intersection(grid), "surface_area": surfaces.area},
        geometry=surfaces, crs=centrelines.crs,
    )
    roads = roads.loc[(roads.surface_area >= 1) & ~roads.centreline.is_empty].reset_index(drop=True)
    roads["length_m"] = shapely.length(roads.centreline.to_numpy())
    return roads


def observation_points(roads):
    """Points every OBSERVATION_SPACING_M along each centreline, and the road of each point."""
    counts = (roads.length_m.to_numpy() // OBSERVATION_SPACING_M).astype(int) + 1
    road = np.repeat(np.arange(len(roads)), counts)
    fractions = np.concatenate([(np.arange(count) + 0.5) / count for count in counts])
    points = shapely.line_interpolate_point(roads.centreline.to_numpy()[road], fractions, normalized=True)
    return gpd.GeoDataFrame(geometry=points, crs=roads.crs), road


def deck_cuts_m(points, dem):
    """Culvert cut under each point whose road height is nearer the uncut ground (a deck) than the cut floor."""
    cuts = cut_path(dem)
    if not cuts.exists():
        raise FileNotFoundError(f"{cuts} is missing; rebuild {dem} with preprocess.dem.write_dem.")
    xy = list(zip(points.geometry.x, points.geometry.y))
    with rasterio.open(dem) as floor, rasterio.open(cuts) as cut:
        ground = np.array([value[0] for value in floor.sample(xy)], float)
        depth = np.array([value[0] for value in cut.sample(xy)], float)
    on_deck = points.geometry.z.to_numpy() > ground + depth / 2
    return np.where(on_deck, depth, 0.0)
