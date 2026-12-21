"""Compile point queries once, retaining each point's leaf and ground elevation."""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
from rasterio.transform import rowcol

from ._kernels.rendering import as_depth_dtype
from .rendering import leaf_water_levels


def geometries_in_grid(features, crs):
    if not isinstance(features, gpd.GeoDataFrame) or features.crs is None:
        raise ValueError("Spatial inputs require a GeoDataFrame with a CRS.")
    result = features.to_crs(crs)
    if (
        result.geometry.isna().any() or result.geometry.is_empty.any()
        or not result.is_valid.all()
    ):
        raise ValueError("Spatial inputs require valid nonempty geometries.")
    return result


@dataclass(frozen=True)
class Observations:
    leaf_ids: np.ndarray
    ground_m: np.ndarray

    @classmethod
    def compile(cls, features, prepared):
        features = geometries_in_grid(features, prepared.crs)
        if not features.geom_type.eq("Point").all():
            raise ValueError("Observations require individual Point geometries.")
        graph = prepared.depression_map.capacity_graph
        labels, elevations = graph.leaf_labels, graph.ground_elevation_m
        if labels is None or elevations is None:
            raise ValueError("Observation preprocessing requires the prepared label and elevation grids.")
        valid = prepared.depression_map.valid_mask
        rr, cc = rowcol(
            prepared.transform, features.geometry.x.to_numpy(), features.geometry.y.to_numpy(),
        )
        rr, cc = np.asarray(rr, dtype=np.intp), np.asarray(cc, dtype=np.intp)
        outside = (rr < 0) | (cc < 0) | (rr >= valid.shape[0]) | (cc >= valid.shape[1])
        if outside.any():
            raise ValueError(f"Observation {np.flatnonzero(outside)[0]} is outside the simulation grid.")
        invalid = ~valid[rr, cc]
        if invalid.any():
            raise ValueError(f"Observation {np.flatnonzero(invalid)[0]} intersects NoData/outside the valid domain.")
        return cls(labels[rr, cc].astype(np.intp), elevations[rr, cc].astype(float))

    def depths(self, state, *, depth_dtype=np.float32):
        """Depth at each point in input row order, rounded once to depth_dtype."""
        depth_dtype = as_depth_dtype(depth_dtype)
        levels = leaf_water_levels(state)
        values = np.maximum(levels[self.leaf_ids] - self.ground_m, 0)
        values[self.leaf_ids == 0] = 0
        with np.errstate(over="raise"):
            return values.astype(depth_dtype)
