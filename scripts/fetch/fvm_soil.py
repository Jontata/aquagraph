"""Danish soil map 2019 (Jordbundskort): topsoil polygons with their JB number and soil type, e.g. JB 4 "fine sand
with clay", which decide how much rain the ground absorbs.
"""

from pathlib import Path

from common import save_geojson, wfs_features

WFS_URL = "https://geodata.fvm.dk/geoserver/Jordbunds_og_terraenforhold/wfs"
LAYER = "Jordbunds_og_terraenforhold:Jordbundskort_2019"
PAGE_SIZE = 1000


def fetch(source: str, bbox, data_dir: Path) -> None:
    save_geojson(wfs_features(WFS_URL, LAYER, bbox, PAGE_SIZE), data_dir / "land_surface" / "soil_jb2019.geojson")
