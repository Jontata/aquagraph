"""Plandata adapter: existing sewer catchments to areas served by a stormwater sewer."""

import warnings
from pathlib import Path

import geopandas as gpd
from rasterio.crs import CRS

from preprocess.common import Bounds, read_clipped

SEWER_TYPES = (1, 2, 3, 4, 5, 6)
# Existing type1201a 1, 2 and 4 drain stormwater; planned types never establish a connection.
SERVED_TYPES = (1, 2, 4)


def read_sewered(path: str | Path, bounds: Bounds, crs: CRS) -> gpd.GeoDataFrame:
    """Served polygons only; where they overlap unserved ones, served wins (warns)."""
    catchments = read_clipped(path, layer=None, columns=["type1201a"], bounds=bounds, crs=crs)
    types = catchments["type1201a"]
    if types.isna().any() or not types.isin(SEWER_TYPES).all() or (
        not types.empty and types.dtype.kind not in "iu"
    ):
        raise ValueError("Existing sewer type1201a must contain integer codes 1 through 6.")
    served = types.isin(SERVED_TYPES)
    served_area = catchments.loc[served].union_all()
    overlap = served_area.intersection(catchments.loc[~served].union_all()).area
    if overlap:
        warnings.warn(
            f"Sewered and unsewered polygons overlap on {overlap:g} m^2; treated as sewered.",
            stacklevel=2,
        )
    return gpd.GeoDataFrame(geometry=catchments.geometry.loc[served], crs=crs)
