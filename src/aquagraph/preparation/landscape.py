"""Prepare reusable catchment data without retaining source elevation arrays."""

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import Affine
from rasterio.crs import CRS
from numpy.typing import NDArray
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import Window

from ..inputs import LandscapeInputs
from ..terrain import DepressionMap, FlowPaths, build_depression_map_and_flow_paths
from .surfaces import add_surface_areas, create_surface_mapping, soil_classes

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
    simulation_boundaries: str | Path | None = None,
    minimum_volume_m3: float = 1.0,
    depth_dtype: type[np.floating] = np.float32,
    keep_flow_paths: bool = False,
) -> PreparedLandscape:
    """Prepare terrain and surface areas once; return only results/metadata.

    All raster handles are closed by their context managers. The temporary
    surface mapping (and with keep_flow_paths the FlowPaths) is returned for
    observation and capture-site compilation; the engine releases them after
    initialization, along with optional rendering grids.
    """
    if not np.isfinite(minimum_volume_m3) or minimum_volume_m3 <= 0:
        raise ValueError("minimum_depression_volume_m3 must be finite and positive.")
    domain_mask = None
    with rasterio.open(inputs.terrain) as terrain:
        crs = terrain.crs
        source_shape = terrain.shape
        if simulation_boundaries is not None:
            boundaries = gpd.read_file(simulation_boundaries)
            if boundaries.crs is None:
                raise ValueError("Simulation boundaries need a CRS.")
            if (
                boundaries.empty or boundaries.geometry.isna().any()
                or boundaries.geometry.is_empty.any() or not boundaries.geometry.is_valid.all()
                or not boundaries.geom_type.isin(["Polygon", "MultiPolygon"]).all()
            ):
                raise ValueError("Simulation boundaries must be valid, nonempty polygons.")
            boundaries = boundaries.to_crs(crs)
            window = geometry_window(terrain, boundaries.geometry)
            transform = terrain.window_transform(window)
            domain_mask = geometry_mask(
                boundaries.geometry, out_shape=(int(window.height), int(window.width)),
                transform=transform, invert=True,
            )
            if not domain_mask.any():
                raise ValueError("Simulation boundaries contain no raster pixel centres.")
        else:
            window = Window(0, 0, terrain.width, terrain.height)
            transform = terrain.transform
        elevation = _read_elevation(terrain, window)
    pixel_area_m2 = abs(transform.a * transform.e - transform.b * transform.d)
    open_boundary_mask = None
    if domain_mask is not None:
        elevation[~domain_mask] = np.nan
        padded = np.pad(domain_mask, 1, constant_values=False)
        interior = domain_mask.copy()
        height, width = domain_mask.shape
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                interior &= padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
        open_boundary_mask = domain_mask & ~interior
        del padded, interior, domain_mask
    surface_mapping = create_surface_mapping(
        inputs.buildings, inputs.roads, soil=inputs.soil, sewered=inputs.sewered, paved=inputs.paved,
        transform=transform, valid_mask=np.isfinite(elevation),
    )
    depression_map, flow_paths = build_depression_map_and_flow_paths(
        elevation, minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2,
        open_boundary_mask=open_boundary_mask, depth_dtype=depth_dtype, keep_flow_paths=keep_flow_paths,
    )
    del elevation, open_boundary_mask
    depression_map = add_surface_areas(depression_map, surface_mapping, soil_classes(inputs.soil))
    return PreparedLandscape(depression_map, transform, crs, source_shape, surface_mapping, flow_paths)
