"""Aquagraph inputs from data/, and the town's roads as intervention sites and observation points."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio.features import geometry_mask, geometry_window
from shapely.geometry import Point, box

from aquagraph import LandscapeInputs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/, for the preprocess adapters
from preprocess.bbr import read_priced_buildings  # noqa: E402
from preprocess.dem import cut_path  # noqa: E402
from preprocess.fvm_soil import HSG_BY_JB, read_soil  # noqa: E402
from preprocess.geodanmark import read_buildings, read_roads  # noqa: E402
from preprocess.orthophoto_paved import read_paved_layer  # noqa: E402
from preprocess.plandata_sewer import read_sewered  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"
OBSERVATION_SPACING_M = 10
BAND_M = 0.8  # width of a building's ground-observation band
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


def load_priced_buildings(dem):
    """Footprints on the DEM with their flood damage_dkk and has_wall, whether the DEM shows the building."""
    path = DATA / "land_surface/buildings.gpkg"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/fetch bbr and scripts/preprocess buildings.")
    with rasterio.open(dem) as source:
        return read_priced_buildings(path, tuple(source.bounds), source.crs)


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


def focus_buildings(buildings, side_km, centre=TOWN_CENTRE):
    """Buildings whose representative point lies in the square of side_km around centre."""
    focus = Point(centre).buffer(side_km * 500, cap_style="square")
    return buildings.loc[buildings.representative_point().within(focus)].reset_index(drop=True)


def sample_building_bands(buildings, dem, roofs):
    """Equal-area ground cell centres in each building's BAND_M band, and the building index per sample.

    Roofs, NoData and cells lowered by a culvert cut (depths there start at the cut floor) are left out. A
    building whose band leaves the DEM grid or keeps no ground samples is dropped; its index is then absent from the
    result.
    """
    sample_x, sample_y, building_index = [], [], []
    with rasterio.open(dem) as terrain, rasterio.open(_existing_cut_path(dem)) as cut:
        crs = terrain.crs
        footprints = buildings.geometry.to_crs(crs)
        bands = footprints.buffer(BAND_M).difference(footprints)
        roofs = roofs.geometry.to_crs(crs)
        grid = box(*terrain.bounds)
        for index, band in enumerate(bands):
            if not grid.covers(band):
                continue
            window = geometry_window(terrain, [band])
            transform = terrain.window_transform(window)
            shape = (int(window.height), int(window.width))
            ground = geometry_mask([band], out_shape=shape, transform=transform, invert=True)
            candidates = roofs.sindex.query(band, predicate="intersects")
            if len(candidates):
                ground &= geometry_mask(roofs.iloc[candidates], out_shape=shape, transform=transform)
            elevation = terrain.read(1, window=window, masked=True)
            ground &= np.isfinite(elevation).filled(False) & ~(cut.read(1, window=window) > 0)
            rows, columns = np.nonzero(ground)
            if not len(rows):
                continue
            x, y = transform * (columns + 0.5, rows + 0.5)
            sample_x.extend(x)
            sample_y.extend(y)
            building_index.extend([index] * len(rows))
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(sample_x, sample_y), crs=crs)
    return points, np.array(building_index, dtype=np.intp)


def _existing_cut_path(dem):
    cuts = cut_path(dem)
    if not cuts.exists():
        raise FileNotFoundError(f"{cuts} is missing; rebuild {dem} with preprocess.dem.write_dem.")
    return cuts


def deck_cuts_m(points, dem):
    """Culvert cut under each point whose road height is nearer the uncut ground (a deck) than the cut floor."""
    xy = list(zip(points.geometry.x, points.geometry.y))
    with rasterio.open(dem) as floor, rasterio.open(_existing_cut_path(dem)) as cut:
        ground = np.array([value[0] for value in floor.sample(xy)], float)
        depth = np.array([value[0] for value in cut.sample(xy)], float)
    on_deck = points.geometry.z.to_numpy() > ground + depth / 2
    return np.where(on_deck, depth, 0.0)
