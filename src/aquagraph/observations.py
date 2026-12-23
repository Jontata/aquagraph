"""Compile point queries once, excluding permanently dry points from depth calculations."""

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


def point_data(features, prepared, name):
    features = geometries_in_grid(features, prepared.crs)
    if not features.geom_type.eq("Point").all():
        raise ValueError(f"{name} require individual Point geometries.")
    graph = prepared.depression_map.capacity_graph
    labels, elevations = graph.leaf_labels, graph.ground_elevation_m
    if labels is None or elevations is None:
        raise ValueError(f"{name} preprocessing requires the prepared label and elevation grids.")
    valid = prepared.depression_map.valid_mask
    rr, cc = rowcol(
        prepared.transform, features.geometry.x.to_numpy(), features.geometry.y.to_numpy(),
    )
    rr, cc = np.asarray(rr, dtype=np.intp), np.asarray(cc, dtype=np.intp)
    outside = (rr < 0) | (cc < 0) | (rr >= valid.shape[0]) | (cc >= valid.shape[1])
    if outside.any():
        raise ValueError(f"{name} {np.flatnonzero(outside)[0]} is outside the simulation grid.")
    if (~valid[rr, cc]).any():
        index = np.flatnonzero(~valid[rr, cc])[0]
        raise ValueError(f"{name} {index} intersects NoData/outside the valid domain.")
    return labels[rr, cc].astype(np.intp), elevations[rr, cc]


@dataclass(frozen=True)
class Observations:
    leaf_ids: np.ndarray
    ground_m: np.ndarray
    floodable_indices: np.ndarray

    @classmethod
    def compile(cls, features, prepared):
        graph = prepared.depression_map.capacity_graph
        leaf_ids, ground_m = point_data(features, prepared, "Observations")
        floodable = ground_m < graph.maximum_leaf_levels_m()[leaf_ids]
        return cls(leaf_ids, ground_m, np.flatnonzero(floodable))

    def depths(self, state, *, depth_dtype=np.float32):
        """Depth at each point in input row order, rounded once to depth_dtype."""
        depth_dtype = as_depth_dtype(depth_dtype)
        values = np.zeros(self.leaf_ids.size, dtype=depth_dtype)
        indices = self.floodable_indices
        if indices.size:
            levels = leaf_water_levels(state)
            depths = np.maximum(levels[self.leaf_ids[indices]] - self.ground_m[indices], 0)
            with np.errstate(over="raise"):
                values[indices] = depths.astype(depth_dtype)
        return values
