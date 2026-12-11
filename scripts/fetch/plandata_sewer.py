"""Adopted sewer catchments (Kloakoplande) from the municipal wastewater plans: polygons with their current
(vaerd1201a) and planned (vaerd1201b) sewer type, e.g. separate, combined or not sewered.
"""

from pathlib import Path

from common import save_geojson, wfs_features

WFS_URL = "https://geoserver.plandata.dk/geoserver/wfs"
LAYER = "pdk:theme_pdk_kloakopland_vedtaget_v"
PAGE_SIZE = 1000


def fetch(source: str, bbox, data_dir: Path) -> None:
    features = wfs_features(WFS_URL, LAYER, bbox, PAGE_SIZE, "objekt_id")
    save_geojson(features, data_dir / "drainage" / "sewer_catchments.geojson")
