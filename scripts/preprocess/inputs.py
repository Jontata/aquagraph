"""One call from fetched Danish sources to validated LandscapeInputs for a study area."""

from collections.abc import Mapping
from pathlib import Path

import rasterio

from aquagraph import LandscapeInputs
from preprocess.common import Bounds
from preprocess.dem import write_dem
from preprocess.fvm_soil import HSG_BY_JB, read_soil
from preprocess.geodanmark import read_buildings, read_roads
from preprocess.orthophoto_paved import read_paved_layer
from preprocess.plandata_sewer import read_sewered


def build_inputs(
    bounds: Bounds,
    dem_path: str | Path,
    *,
    terrain: str | Path,
    surface: str | Path,
    geodanmark: str | Path,
    soil: str | Path | None = None,
    sewers: str | Path | None = None,
    paved: str | Path | None = None,
    soil_classes: Mapping[int, str] = HSG_BY_JB,
    burn_culverts: bool = True,
) -> LandscapeInputs:
    """Write the DEM for bounds (terrain CRS) to dem_path, then adapt every layer to them.

    Bounds must cover the AOI and relevant upstream terrain, not just its polygon bounds.
    Graph selection happens later; the roof merge decides footprint-edge pixels per window.
    The DEM and the buildings layer come from one
    GeoDanmark file in one call, so they always pair. dem_path must not exist yet.
    paved is the GeoPackage `python scripts/preprocess paved` writes from the orthophoto.
    """
    write_dem(terrain, surface, geodanmark, dem_path, bounds=bounds, burn_culverts=burn_culverts)
    with rasterio.open(dem_path) as dem:
        crs = dem.crs
    return LandscapeInputs(
        dem_path,
        read_buildings(geodanmark, bounds, crs),
        read_roads(geodanmark, bounds, crs),
        soil=read_soil(soil, bounds, crs, soil_classes) if soil is not None else None,
        sewered=read_sewered(sewers, bounds, crs) if sewers is not None else None,
        paved=read_paved_layer(paved, bounds, crs) if paved is not None else None,
    )
