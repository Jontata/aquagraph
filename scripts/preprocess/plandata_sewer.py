"""Plandata adapter: existing sewer catchments to areas served by a stormwater sewer."""

import warnings
from pathlib import Path

import geopandas as gpd
from rasterio.crs import CRS

from preprocess.common import Bounds, read_clipped

SEWER_TYPES = (1, 2, 3, 4, 5, 6)
# Existing type1201a 1, 2 and 4 drain stormwater.
SERVED_TYPES = (1, 2, 4)
# Plandata objekt_id of catchments assumed connected: their stormwater sewer (type1201b 1, 2 or 4) is still
# registered as planned, but at least half of their buildings of 60 m2 or more date from 2020 or later.
# Each with a point inside it (EPSG:25832), which tells whether a study area must contain the catchment.
BUILT_PLANNED = {
    11267096: (545763, 6290875),
    11267099: (553941, 6299143),
    11267110: (549757, 6305528),
    11267111: (549937, 6306008),
    11267138: (552167, 6305593),
    11267142: (551860, 6305240),
    11267143: (551785, 6304879),
    11267145: (547683, 6305143),
    11267220: (546336, 6310085),
    11267277: (551260, 6303098),
    11267278: (551111, 6303098),
    11267279: (551397, 6303052),
    11267283: (551769, 6304335),
    11267404: (551435, 6307029),
    11267412: (551395, 6304809),
    11267419: (549725, 6305097),
    11267420: (551556, 6305740),
}


def read_sewered(path: str | Path, bounds: Bounds, crs: CRS) -> gpd.GeoDataFrame:
    """Served polygons only; where they overlap unserved ones, served wins (warns)."""
    catchments = read_clipped(path, layer=None, columns=["type1201a", "objekt_id"], bounds=bounds, crs=crs)
    types = catchments["type1201a"]
    if types.isna().any() or not types.isin(SEWER_TYPES).all() or (
        not types.empty and types.dtype.kind not in "iu"
    ):
        raise ValueError("Existing sewer type1201a must contain integer codes 1 through 6.")
    ids = catchments["objekt_id"]
    points = gpd.GeoSeries.from_xy(*zip(*BUILT_PLANNED.values()), index=list(BUILT_PLANNED), crs=25832).to_crs(crs)
    missing = sorted(set(points.cx[bounds[0]:bounds[2], bounds[1]:bounds[3]].index) - set(ids))
    if missing:
        raise ValueError(f"{path}: no catchment has the BUILT_PLANNED objekt_id {missing}; update the list.")
    served = types.isin(SERVED_TYPES) | ids.isin(BUILT_PLANNED)
    served_area = catchments.loc[served].union_all()
    overlap = served_area.intersection(catchments.loc[~served].union_all()).area
    if overlap:
        warnings.warn(
            f"Sewered and unsewered polygons overlap on {overlap:g} m^2; treated as sewered.",
            stacklevel=2,
        )
    return gpd.GeoDataFrame(geometry=catchments.geometry.loc[served], crs=crs)
