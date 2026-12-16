"""FVM Jordbundskort adapter: JB_nr soil classes to hydrologic soil groups.

Not an official conversion. Each JB class gets the NRCS group whose clay range (A <10 %,
B 10-20 %, C 20-40 %, D >40 %) contains the midpoint of the class's clay range (ESB report,
Table 1); a midpoint on a boundary takes the higher group. NRCS group A also needs >90 % sand,
so the clayey sands JB 3-4 are B. Water table and drainage are ignored. Humus (11) is D, treated
as wet and undrained. JB 10 and 12 are unmapped.
https://esdac.jrc.ec.europa.eu/ESDB_Archive/ESBN/Backup_old/docs/1999-rep6/DENM05.pdf
https://directives.nrcs.usda.gov/sites/default/files2/1749747316/Subpart%20C%20%E2%80%93%20Hydrologic%20Soil%20Groups.pdf
"""

from collections.abc import Mapping
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.crs import CRS

from preprocess.common import Bounds, read_clipped

HSG_BY_JB = {1: "A", 2: "A", 3: "B", 4: "B", 5: "B", 6: "B", 7: "C", 8: "C", 9: "D", 11: "D"}


def read_soil(
    path: str | Path, bounds: Bounds, crs: CRS, classes: Mapping[int, str] = HSG_BY_JB,
) -> gpd.GeoDataFrame:
    """Soil polygons labelled by classes[JB_nr] (default: hydrologic soil groups)."""
    soil = read_clipped(path, layer=None, columns=["JB_nr"], bounds=bounds, crs=crs)
    numbers = soil["JB_nr"].to_numpy(dtype=np.float64)
    if not np.isfinite(numbers).all() or np.any(numbers != np.floor(numbers)):
        raise ValueError("Soil JB_nr values must be integers.")
    codes = numbers.astype(int).tolist()
    unmapped = sorted(set(codes) - classes.keys())
    if unmapped:
        raise ValueError(f"Soil JB_nr values have no soil class: {unmapped}.")
    labels = [classes[code] for code in codes]
    return gpd.GeoDataFrame({"soil_class": labels}, geometry=soil.geometry, crs=crs)
