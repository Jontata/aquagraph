"""FVM Jordbundskort adapter: JB_kode soil classes to hydrologic soil groups.

The map leaves out towns, sealed ground and water; those cells take the nearest mapped soil.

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
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin, xy
from shapely import points
from shapely.geometry import shape

from preprocess.common import Bounds, read_clipped

HSG_BY_JB = {1: "A", 2: "A", 3: "B", 4: "B", 5: "B", 6: "B", 7: "C", 8: "C", 9: "D", 11: "D"}
CELL_M = 10  # the map's own grid
TILE_CELLS = 20  # about the core's rasterization tile, so no polygon is rasterized whole in many tiles
MARGIN_M = 1000  # gaps in the study area reach 650 m, so fills do not depend on the window


def read_soil(
    path: str | Path, bounds: Bounds, crs: CRS, classes: Mapping[int, str] = HSG_BY_JB,
) -> gpd.GeoDataFrame:
    """Soil polygons covering bounds, labelled by classes[JB_kode] (default: hydrologic soil groups)."""
    left, bottom, right, top = bounds
    area = (left - MARGIN_M, bottom - MARGIN_M, right + MARGIN_M, top + MARGIN_M)
    soil = read_clipped(path, layer=None, columns=["JB_kode"], bounds=area, crs=crs)
    numbers = soil["JB_kode"].to_numpy(dtype=np.float64)
    if not np.isfinite(numbers).all() or np.any(numbers != np.floor(numbers)):
        raise ValueError("Soil JB_kode values must be integers.")
    codes = numbers.astype(int).tolist()
    unmapped = sorted(set(codes) - classes.keys())
    if unmapped:
        raise ValueError(f"Soil JB_kode values have no soil class: {unmapped}.")
    filled = _fill_gaps(soil.assign(JB_kode=codes).explode(ignore_index=True), area) if codes else []
    return gpd.GeoDataFrame(
        {"soil_class": [classes[code] for _, code in filled]}, geometry=[polygon for polygon, _ in filled], crs=crs,
    ).cx[left:right, bottom:top].reset_index(drop=True)


def _fill_gaps(soil, area):
    """(polygon, JB code) pairs covering the area, cut on the TILE_CELLS grid."""
    left, bottom = (np.floor(value / CELL_M) * CELL_M for value in area[:2])
    right, top = (np.ceil(value / CELL_M) * CELL_M for value in area[2:])
    transform = from_origin(left, top, CELL_M, CELL_M)
    size = int((top - bottom) / CELL_M), int((right - left) / CELL_M)
    codes = rasterize(zip(soil.geometry, soil["JB_kode"]), size, transform=transform, fill=0, dtype="int32")
    rows, columns = np.nonzero(codes == 0)
    if rows.size:
        cell, nearest = soil.sindex.nearest(points(*xy(transform, rows, columns)))
        fills = np.full(rows.size, np.iinfo("int32").max)
        np.minimum.at(fills, cell, soil["JB_kode"].to_numpy()[nearest])  # equally near soils: the sandier one
        codes[rows, columns] = fills
    return [
        (shape(polygon), int(code))
        for row in range(0, size[0], TILE_CELLS)
        for column in range(0, size[1], TILE_CELLS)
        for polygon, code in shapes(
            codes[row:row + TILE_CELLS, column:column + TILE_CELLS],
            transform=transform * Affine.translation(column, row),
        )
    ]
