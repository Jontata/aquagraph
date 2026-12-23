"""Prepare reusable catchment data without retaining source elevation arrays."""

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import Affine
from rasterio.crs import CRS
from numpy.typing import NDArray
from rasterio.windows import Window

from ..inputs import LandscapeInputs
from ..terrain import DepressionMap, FlowPaths, build_depression_map_and_flow_paths
from .domain import select_domain
from .surfaces import NODATA, add_surface_areas, create_surface_mapping, soil_classes

_TILE_SIZE = 512


@dataclass(frozen=True)
class PreparedLandscape:
    depression_map: DepressionMap
    transform: Affine
    crs: CRS
    source_shape: tuple[int, int]
    surface_mapping: np.ndarray
    flow_paths: FlowPaths | None = None


def _read_elevation(dem: rasterio.io.DatasetReader, window: Window) -> NDArray[np.float32]:
    """Tiled windowed read; scale and offset applied, NoData as NaN."""
    height, width = int(window.height), int(window.width)
    elevation = np.empty((height, width), dtype=np.float32)
    for row in range(0, height, _TILE_SIZE):
        for col in range(0, width, _TILE_SIZE):
            tile = Window(
                window.col_off + col, window.row_off + row,
                min(_TILE_SIZE, width - col), min(_TILE_SIZE, height - row),
            )
            values = dem.read(1, window=tile, masked=True).astype(np.float32)
            values = values * dem.scales[0] + dem.offsets[0]
            elevation[row:row + tile.height, col:col + tile.width] = values.filled(np.nan)
    return elevation


def prepare_landscape(
    inputs: LandscapeInputs,
    *,
    simulation_boundaries: str | Path | gpd.GeoDataFrame | None = None,
    minimum_volume_m3: float = 1.0,
    depth_dtype: type[np.floating] = np.float32,
    keep_flow_paths: bool = False,
    required_features: tuple[gpd.GeoDataFrame, ...] = (),
) -> PreparedLandscape:
    """Prepare terrain and surface areas once; return only results/metadata.

    All raster handles are closed by their context managers. The temporary
    surface mapping (and with keep_flow_paths the FlowPaths) is returned for
    observation and capture-site compilation; the engine releases them after
    initialization, along with optional rendering grids.
    """
    if not np.isfinite(minimum_volume_m3) or minimum_volume_m3 <= 0:
        raise ValueError("minimum_depression_volume_m3 must be finite and positive.")
    with rasterio.open(inputs.terrain) as terrain:
        crs = terrain.crs
        source_shape = terrain.shape
        window = Window(0, 0, terrain.width, terrain.height)
        transform = terrain.transform
        elevation = _read_elevation(terrain, window)
    pixel_area_m2 = abs(transform.a * transform.e - transform.b * transform.d)
    surface_mapping = create_surface_mapping(
        inputs.buildings, inputs.roads, soil=inputs.soil, sewered=inputs.sewered, paved=inputs.paved,
        transform=transform, valid_mask=np.isfinite(elevation),
    )
    depression_map, flow_paths = build_depression_map_and_flow_paths(
        elevation, minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2,
        depth_dtype=depth_dtype, keep_flow_paths=keep_flow_paths,
    )
    del elevation
    if simulation_boundaries is not None:
        depression_map = select_domain(
            depression_map, simulation_boundaries, transform, crs, required_features,
        )
        surface_mapping[~depression_map.valid_mask] = NODATA
    depression_map = add_surface_areas(depression_map, surface_mapping, soil_classes(inputs.soil))
    return PreparedLandscape(depression_map, transform, crs, source_shape, surface_mapping, flow_paths)
