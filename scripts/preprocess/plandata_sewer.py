"""Plandata adapter: existing sewer catchments to areas served by a stormwater sewer."""

import warnings
from pathlib import Path

import geopandas as gpd
from pyogrio import read_info
from rasterio.crs import CRS

from preprocess.common import Bounds, read_clipped

SEWER_TYPES = (1, 2, 3, 4, 5, 6)
# Existing type1201a 1, 2 and 4 drain stormwater.
SERVED_TYPES = (1, 2, 4)
# Plandata objekt_id of catchments assumed connected: their stormwater sewer (type1201b 1, 2 or 4) is still
# registered as planned, but at least half of their buildings of 60 m2 or more date from 2020 or later.
BUILT_PLANNED_IDS = (
    11267096, 11267099, 11267110, 11267111, 11267138, 11267142, 11267143, 11267145, 11267220,
    11267277, 11267278, 11267279, 11267283, 11267404, 11267412, 11267419, 11267420,
)


def read_sewered(path: str | Path, bounds: Bounds, crs: CRS) -> gpd.GeoDataFrame:
    """Served polygons only; where they overlap unserved ones, served wins (warns)."""
    columns = ["type1201a"] + [name for name in ["objekt_id"] if name in read_info(path)["fields"]]
    catchments = read_clipped(path, layer=None, columns=columns, bounds=bounds, crs=crs)
    types = catchments["type1201a"]
    if types.isna().any() or not types.isin(SEWER_TYPES).all() or (
        not types.empty and types.dtype.kind not in "iu"
    ):
        raise ValueError("Existing sewer type1201a must contain integer codes 1 through 6.")
    served = types.isin(SERVED_TYPES)
    if "objekt_id" in catchments:
        served |= catchments["objekt_id"].isin(BUILT_PLANNED_IDS)
    served_area = catchments.loc[served].union_all()
    overlap = served_area.intersection(catchments.loc[~served].union_all()).area
    if overlap:
        warnings.warn(
            f"Sewered and unsewered polygons overlap on {overlap:g} m^2; treated as sewered.",
            stacklevel=2,
        )
    return gpd.GeoDataFrame(geometry=catchments.geometry.loc[served], crs=crs)
