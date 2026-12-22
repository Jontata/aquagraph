"""Fetch public input data for the default 11.5 × 22.4 km study area into data/.

    python scripts/fetch <source> [<source> ...] [--bbox MINX MINY MAXX MAXY] [--data-dir DIR]
    python scripts/fetch all          # every source except orthophoto

    orthophoto  data/imagery/orthophoto.tif               aerial photo, 10 cm, RGB + near-infrared (paved ground)
    terrain     data/elevation/terrain.tif                ground heights, 0.4 m
    surface     data/elevation/surface.tif                heights incl. buildings and vegetation, 0.4 m
    geodanmark  data/land_surface/geodanmark.gpkg         buildings, roads, water, vegetation, drainage objects
    bbr         data/land_surface/bbr.json                building register: use, built area, status, point
    soil        data/land_surface/soil_jb2019.geojson     topsoil types (JB number)
    sewer       data/drainage/sewer_catchments.geojson    sewer catchments with sewer type

Raster tiles are downloaded to data/<theme>/tiles/<source>/ and deleted once the merged file matches them;
an interrupted run resumes from the tiles. A source whose merged file exists is skipped.
"""

import argparse
from pathlib import Path

import datafordeler_bbr
import datafordeler_geodanmark
import datafordeler_raster
import fvm_soil
import plandata_sewer
from common import DATA_DIR, DEFAULT_BBOX

SOURCES = {
    "orthophoto": datafordeler_raster,
    "terrain": datafordeler_raster,
    "surface": datafordeler_raster,
    "geodanmark": datafordeler_geodanmark,
    "bbr": datafordeler_bbr,
    "soil": fvm_soil,
    "sewer": plandata_sewer,
}
OPTIONAL_SOURCES = {"orthophoto"}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sources", nargs="+", choices=[*SOURCES, "all"])
parser.add_argument("--bbox", nargs=4, type=float, default=DEFAULT_BBOX, metavar=("MINX", "MINY", "MAXX", "MAXY"),
                    help="EPSG:25832, default: the 11.5 × 22.4 km study area")
parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
args = parser.parse_args()

required_sources = [source for source in SOURCES if source not in OPTIONAL_SOURCES]
for source in required_sources if "all" in args.sources else args.sources:
    SOURCES[source].fetch(source, args.bbox, args.data_dir)
