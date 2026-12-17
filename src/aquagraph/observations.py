"""Compile spatial queries once, retaining only observation-to-leaf minima."""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
from rasterio.features import geometry_mask
from rasterio.transform import rowcol
from rasterio.windows import Window, transform as window_transform
from shapely.geometry import Polygon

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


def geometry_cells(geometry, shape, transform):
    """Rasterize only a geometry's local window, including rotated grids."""
    inverse = ~transform
    corners = [inverse * (x, y) for x, y in geometry.envelope.exterior.coords]
    columns, rows = np.asarray(corners).T
    left, top = np.floor([columns.min(), rows.min()]).astype(int)
    right, bottom = np.ceil([columns.max(), rows.max()]).astype(int)
    left, top = max(left, 0), max(top, 0)
    right, bottom = min(right, shape[1]), min(bottom, shape[0])
    if right <= left or bottom <= top:
        return np.array([], dtype=int), np.array([], dtype=int)
    window = Window(left, top, right - left, bottom - top)
    mask = geometry_mask(
        [geometry], out_shape=(bottom - top, right - left),
        transform=window_transform(window, transform), invert=True,
    )
    rr, cc = np.nonzero(mask)
    return rr + top, cc + left


@dataclass(frozen=True)
class Observations:
    count: int
    output_indices: np.ndarray
    leaf_ids: np.ndarray
    ground_m: np.ndarray

    @classmethod
    def compile(cls, features, prepared):
        features = geometries_in_grid(features, prepared.crs)
        graph = prepared.depression_map.capacity_graph
        labels, elevations = graph.leaf_labels, graph.ground_elevation_m
        if labels is None or elevations is None:
            raise ValueError("Observation preprocessing requires the prepared label and elevation grids.")
        valid = prepared.depression_map.valid_mask
        grid = Polygon([prepared.transform * point for point in (
            (0, 0), (valid.shape[1], 0), (valid.shape[1], valid.shape[0]), (0, valid.shape[0]),
        )])
        outputs, leaves, ground = [], [], []
        for index, geometry in enumerate(features.geometry):
            if not grid.covers(geometry):
                raise ValueError(f"Observation {index} is outside the simulation grid.")
            if geometry.geom_type == "Point":
                rr, cc = rowcol(prepared.transform, [geometry.x], [geometry.y])
                rr, cc = np.asarray(rr), np.asarray(cc)
                if (
                    np.any(rr < 0) or np.any(cc < 0)
                    or np.any(rr >= valid.shape[0]) or np.any(cc >= valid.shape[1])
                ):
                    raise ValueError(f"Observation {index} is outside the simulation grid.")
            elif geometry.geom_type in ("Polygon", "MultiPolygon"):
                rr, cc = geometry_cells(geometry, valid.shape, prepared.transform)
                if not valid[rr, cc].all():
                    raise ValueError(f"Observation {index} intersects NoData/outside the valid domain.")
                # Region queries observe ground, never this or neighbouring roofs.
                keep = ~np.isin(prepared.surface_mapping[rr, cc], [2, 256])
                rr, cc = rr[keep], cc[keep]
            else:
                raise ValueError("Observations must be points or polygon ground-sampling regions.")
            if not len(rr) or not valid[rr, cc].all():
                raise ValueError(f"Observation {index} has no valid ground samples or intersects NoData.")
            ids, inverse = np.unique(labels[rr, cc], return_inverse=True)
            minima = np.full(len(ids), np.inf)
            np.minimum.at(minima, inverse, elevations[rr, cc])
            outputs.extend([index] * len(ids))
            leaves.extend(ids)
            ground.extend(minima)
        return cls(
            len(features), np.asarray(outputs, dtype=np.intp),
            np.asarray(leaves, dtype=np.intp), np.asarray(ground, dtype=float),
        )

    def depths(self, state, *, depth_dtype=np.float32):
        """Deepest observed depth per feature, rounded once to depth_dtype."""
        depth_dtype = as_depth_dtype(depth_dtype)
        levels = leaf_water_levels(state)
        values = np.maximum(levels[self.leaf_ids] - self.ground_m, 0)
        values[self.leaf_ids == 0] = 0
        result = np.zeros(self.count, dtype=depth_dtype)
        with np.errstate(over="raise"):
            np.maximum.at(result, self.output_indices, values.astype(depth_dtype))
        return result
