"""GeoDanmark adapter: `bygning` footprints and `vejmidte` centrelines with a width."""

from pathlib import Path

import geopandas as gpd
from rasterio.crs import CRS

from preprocess.common import Bounds, read_clipped

IGNORED_ROAD_CATEGORIES = frozenset({"Fiktiv"})
# Full road width in metres; the core buffers each centreline by half of it.
ROAD_WIDTHS_M = {
    "Lille vej": 5.0,
    "Adgangsvej": 4.4,
    "Anden vej": 4.8,
    "Mellem vej": 5.3,
    "Hovedsti": 2.0,
    "Mindre sti": 1.8,
    "Fordelingsrute": 7.5,
    "Cykelsti langs vej": 1.8,
    "Stor vej": 6.4,
    "Hovedrute": 8.7,
    "Cykelbane langs vej": 1.8,
}


def read_buildings(path: str | Path, bounds: Bounds, crs: CRS) -> gpd.GeoDataFrame:
    return read_clipped(path, layer="bygning", columns=[], bounds=bounds, crs=crs)


def read_roads(path: str | Path, bounds: Bounds, crs: CRS) -> gpd.GeoDataFrame:
    """Centrelines that may reach into bounds once buffered; unmapped categories raise."""
    margin = max(ROAD_WIDTHS_M.values()) / 2
    left, bottom, right, top = bounds
    roads = read_clipped(
        path, layer="vejmidte", columns=["vejkategori"],
        bounds=(left - margin, bottom - margin, right + margin, top + margin), crs=crs,
    )
    roads = roads.loc[~roads["vejkategori"].isin(IGNORED_ROAD_CATEGORIES)]
    missing = roads.loc[~roads["vejkategori"].isin(ROAD_WIDTHS_M), "vejkategori"]
    if not missing.empty:
        raise ValueError(f"Road categories have no width: {sorted({str(v) for v in missing})}.")
    width = roads["vejkategori"].map(ROAD_WIDTHS_M).astype(float)
    return gpd.GeoDataFrame({"width_m": width}, geometry=roads.geometry, crs=crs)
