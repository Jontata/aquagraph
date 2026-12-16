"""Read a source layer clipped to bounds and reprojected to the terrain CRS."""

from pathlib import Path

import geopandas as gpd
from pyogrio import read_info
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

Bounds = tuple[float, float, float, float]


def read_clipped(
    path: str | Path,
    *,
    layer: str | None,
    columns: list[str],
    bounds: Bounds,
    crs: CRS,
) -> gpd.GeoDataFrame:
    """Bounding-box read of a layer; bounds are in the target CRS."""
    info = read_info(path, layer=layer)
    name = f"{path}: {layer or 'features'}"
    if info["crs"] is None:
        raise ValueError(f"{name} need a CRS.")
    missing = sorted(set(columns) - set(info["fields"]))
    if missing:
        raise ValueError(f"{name} lack columns {missing}.")
    source_bounds = transform_bounds(crs, info["crs"], *bounds, densify_pts=21)
    features = gpd.read_file(path, layer=layer, columns=columns, bbox=source_bounds)
    return features.to_crs(crs)
