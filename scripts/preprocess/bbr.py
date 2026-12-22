"""BBR adapter: GeoDanmark footprints priced by flood damage at the OS2/Skybrud rates."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.crs import CRS
from rasterio.features import geometry_mask, geometry_window

from preprocess.common import Bounds, read_clipped

COMPLETED_STATUS = "6"
MAX_MATCH_DISTANCE_M = 5.0
MIN_WALL_HEIGHT_M = 1.5
MIN_WALL_SHARE = 0.5

RESIDENTIAL_USES = (110, 120, 121, 122, 130, 131, 132, 140, 150, 160, 185, 190)
SUMMER_HOUSE_USES = (510, 540)
LOW_VALUE_COMMERCIAL_USES = (211, 212, 213, 214, 215, 216, 218, 310, 313, 314, 319, 323, 534, 535)
COMMERCIAL_USES = (
    210, 217, 219, 220, 221, 222, 223, 229, 290, 311, 312, 315, 320, 321, 322, 324, 325, 329, 330, 331, 332, 333,
    334, 339, 390, 416, 432, 520, 521, 522, 523, 529, 530, 531, 532, 533, 539,
)
UTILITY_USES = (230, 231, 232, 233, 234, 239)
CULTURE_USES = (410, 411, 412, 413, 414, 415, 419)
PUBLIC_USES = (420, 421, 422, 429, 430, 431, 433, 439, 440, 441, 442, 443, 444, 449, 490)
GARAGE_USES = (910, 920, 930)
ANNEX_USES = (585, 590)

DKK_PER_M2_BY_USE = {
    **dict.fromkeys(RESIDENTIAL_USES, 1257.0),
    **dict.fromkeys(SUMMER_HOUSE_USES, 1249.0),
    **dict.fromkeys(LOW_VALUE_COMMERCIAL_USES, 351.63),
    **dict.fromkeys(COMMERCIAL_USES + UTILITY_USES + CULTURE_USES + PUBLIC_USES, 1407.0),
}
OTHER_USE_DKK_PER_M2 = 1000.0
GARAGE_OR_ANNEX_DKK = 30000.0


def flood_damage_dkk(use_codes: pd.Series, built_area_m2: pd.Series) -> pd.Series:
    """NaN where the damage depends on a built area that BBR lacks."""
    use_codes = pd.to_numeric(use_codes)
    dkk_per_m2 = use_codes.map(DKK_PER_M2_BY_USE).fillna(OTHER_USE_DKK_PER_M2)
    area_damage_dkk = built_area_m2.where(built_area_m2 > 0) * dkk_per_m2
    return area_damage_dkk.mask(use_codes.isin(GARAGE_USES + ANNEX_USES), GARAGE_OR_ANNEX_DKK)


def match_footprints(bbr_buildings: pd.DataFrame, footprints: gpd.GeoDataFrame) -> pd.Series:
    """Tuple of footprint positions per BBR building: linked by BBRUUID, else the only nearest footprint."""
    positions = pd.Series(np.arange(len(footprints)))
    positions_by_bbr_id = positions.groupby(footprints["BBRUUID"].to_numpy()).agg(tuple)
    linked = bbr_buildings["id_lokalId"].map(positions_by_bbr_id).dropna()

    unlinked = bbr_buildings.drop(linked.index)
    points = shapely.from_wkt(unlinked["byg404Koordinat"].to_numpy())
    point_positions, footprint_positions = footprints.sindex.nearest(
        points, return_all=True, max_distance=MAX_MATCH_DISTANCE_M,
    )
    nearest = pd.Series(footprint_positions, index=unlinked.index[point_positions])
    only_nearest = nearest[~nearest.index.duplicated(keep=False)]
    return pd.concat([linked, only_nearest.map(lambda position: (position,))])


def price_footprints(bbr_buildings: pd.DataFrame, footprints: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """One row per matched footprint, merged where one BBR building spans several, with its total damage_dkk."""
    completed = bbr_buildings[bbr_buildings["status"] == COMPLETED_STATUS]
    matched = pd.DataFrame({
        "positions": match_footprints(completed, footprints),
        "damage_dkk": flood_damage_dkk(completed["byg021BygningensAnvendelse"], completed["byg041BebyggetAreal"]),
    }).dropna()
    damage_dkk = matched.groupby("positions")["damage_dkk"].sum()
    merged = [footprints.geometry.iloc[list(positions)].union_all() for positions in damage_dkk.index]
    return gpd.GeoDataFrame({"damage_dkk": damage_dkk.to_numpy()}, geometry=merged, crs=footprints.crs)


def has_wall(footprints: gpd.GeoSeries, terrain_path: str | Path, surface_path: str | Path) -> list[bool]:
    """False for buildings newer than the lidar survey, which the DEM shows as open ground."""
    with rasterio.open(terrain_path) as terrain, rasterio.open(surface_path) as surface:
        if terrain.transform != surface.transform or terrain.shape != surface.shape:
            raise ValueError("Terrain and surface must share one grid.")
        return [_wall_share(footprint, terrain, surface) >= MIN_WALL_SHARE for footprint in footprints]


def _wall_share(footprint, terrain, surface) -> float:
    window = geometry_window(terrain, [footprint])
    height_m = surface.read(1, window=window, masked=True) - terrain.read(1, window=window, masked=True)
    inside = geometry_mask(
        [footprint], out_shape=height_m.shape, transform=terrain.window_transform(window), invert=True,
    )
    return np.mean(height_m[inside].compressed() >= MIN_WALL_HEIGHT_M)


def write_priced_buildings(
    bbr_path: str | Path,
    geodanmark_path: str | Path,
    terrain_path: str | Path,
    surface_path: str | Path,
    output_path: str | Path,
) -> gpd.GeoDataFrame:
    bbr_buildings = pd.DataFrame(json.loads(Path(bbr_path).read_text(encoding="utf-8")))
    footprints = gpd.read_file(geodanmark_path, layer="bygning", columns=["BBRUUID"])
    buildings = price_footprints(bbr_buildings, footprints)
    buildings["has_wall"] = has_wall(buildings.geometry, terrain_path, surface_path)
    buildings.to_file(output_path, driver="GPKG")
    return buildings


def read_priced_buildings(path: str | Path, bounds: Bounds, crs: CRS) -> gpd.GeoDataFrame:
    return read_clipped(path, layer=None, columns=["damage_dkk", "has_wall"], bounds=bounds, crs=crs)
