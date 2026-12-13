"""Prepare reusable watershed data without retaining source elevation arrays."""

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.features import geometry_mask, geometry_window

from depression_map import DepressionMap, build_depression_map
from depression_map.merge_terrain_surface import merge_terrain_surface


@dataclass(frozen=True)
class PreparedDepressionMap:
    depression_map: DepressionMap
    transform: Affine
    crs: CRS
    source_shape: tuple[int, int]


def prepare_depression_map(
    terrain_topography: str | Path,
    surface_topography: str | Path,
    land_cover: str | Path,
    *,
    simulation_boundaries: str | Path | None = None,
    minimum_volume_m3: float = 1.0,
) -> PreparedDepressionMap:
    """Load, merge, mask and analyze elevations; return only results/metadata.

    All raster handles are closed by their context managers. Elevations and
    temporary masks are local and are not retained by the returned object.
    """
    if not np.isfinite(minimum_volume_m3) or minimum_volume_m3 <= 0:
        raise ValueError("mimimum_depression_volume_m3 must be finite and positive.")
    window = None
    domain_mask = None
    with rasterio.open(terrain_topography) as terrain:
        if terrain.crs is None or not terrain.crs.is_projected:
            raise ValueError("Topography must use a projected CRS with metre units.")
        if terrain.crs.linear_units_factor[1] != 1.0:
            raise ValueError("Topography must use metre units.")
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
            transform = terrain.transform
    pixel_area_m2 = abs(transform.a * transform.e - transform.b * transform.d)
    elevation = merge_terrain_surface(
        terrain_topography, surface_topography, land_cover, window=window,
    )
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
    depression_map = build_depression_map(
        elevation, minimum_volume_m3=minimum_volume_m3,
        pixel_area_m2=pixel_area_m2, open_boundary_mask=open_boundary_mask,
    )
    return PreparedDepressionMap(depression_map, transform, crs, source_shape)
