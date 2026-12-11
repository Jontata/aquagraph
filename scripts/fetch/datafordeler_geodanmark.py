"""GeoDanmark map objects from Datafordeler: buildings, roads, railways, lakes, streams, forest, hedges, trees,
wetlands, gullies, manholes and more, as one GeoPackage with a layer per object type, holding outlines and attributes.
"""

import re
from pathlib import Path

import geopandas as gpd

from common import datafordeler_api_key, get_bytes, wfs_features

WFS_URL = "https://wfs.datafordeler.dk/GEODKV/GEODKV_WFS/1.0.0/WFS"
NAMESPACE = "geodkv_v001"
PAGE_SIZE = 10000


def object_types(api_key: str) -> list[str]:
    capabilities = get_bytes(WFS_URL, {"service": "WFS", "request": "GetCapabilities", "apikey": api_key}).decode()
    return sorted(set(re.findall(rf"<Name>{NAMESPACE}:(\w+)_current</Name>", capabilities)))


def fetch(source: str, bbox, data_dir: Path) -> None:
    api_key = datafordeler_api_key()
    target = data_dir / "land_surface" / "geodanmark.gpkg"
    partial = target.with_name(target.name + ".part")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.unlink(missing_ok=True)
    for object_type in object_types(api_key):
        features = wfs_features(WFS_URL, f"{NAMESPACE}:{object_type}_current", bbox, PAGE_SIZE, "objectid",
                                apikey=api_key)
        if features:
            layer = gpd.GeoDataFrame.from_features(features, crs="EPSG:25832")
            layer.to_file(partial, layer=object_type, driver="GPKG")
            print(f"{target.name}/{object_type}: {len(layer)} objects")
    partial.replace(target)
