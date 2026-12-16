"""Finite event capture from exclusively assigned road-surface runoff."""

from dataclasses import dataclass
import logging

import numpy as np
from rasterio.features import rasterize

from .observations import geometries_in_grid
from .runoff import curve_number_runoff_mm

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RoadCapture:
    road_count: int
    road_indices: np.ndarray
    leaf_ids: np.ndarray
    sewered: np.ndarray
    areas_m2: np.ndarray
    capacity_weights: np.ndarray

    @classmethod
    def compile(cls, roads, prepared):
        """Road polygons must be physical, deduplicated surfaces in stable row order."""
        roads = geometries_in_grid(roads, prepared.crs)
        if not roads.geom_type.isin(["Polygon", "MultiPolygon"]).all():
            raise ValueError("Runoff roads require polygon surfaces.")
        if "surface_area" not in roads:
            raise ValueError("Runoff roads require nominal surface_area in m2.")
        areas = roads.surface_area.to_numpy(dtype=float)
        if not np.isfinite(areas).all() or (areas <= 0).any():
            raise ValueError("Road surface_area must be finite and positive.")
        labels = prepared.depression_map.capacity_graph.leaf_labels
        if labels is None:
            raise ValueError("Road preprocessing requires the prepared watershed grid.")
        # First physical road owns overlaps; a street cell supplies water only once.
        owners = np.zeros(labels.shape, dtype=np.int32)
        if len(roads):
            owners = rasterize(
                [(geometry, i + 1) for i, geometry in reversed(list(enumerate(roads.geometry)))],
                out_shape=labels.shape, transform=prepared.transform, dtype="int32",
            )
        classes = prepared.surface_mapping
        selected = (owners > 0) & (labels > 0) & np.isin(classes, [3, 257])
        keys = np.column_stack((
            owners[selected] - 1, labels[selected], classes[selected] == 257,
        ))
        keys, counts = np.unique(keys, axis=0, return_counts=True)
        if len(keys):
            road, leaf, sewered = keys.T
        else:
            road = leaf = sewered = np.array([], dtype=int)
        cell_area = prepared.depression_map.pixel_area_m2
        mapped = np.bincount(road, weights=counts * cell_area, minlength=len(roads))
        absent = np.count_nonzero(mapped == 0)
        if absent:
            logger.warning(
                "%s physical roads have no retained-watershed street cells; their capture is unused.",
                absent,
            )
        weights = counts * cell_area / np.maximum(areas, mapped)[road]
        return cls(len(roads), road, leaf, sewered.astype(bool), counts * cell_area, weights)

    def apply(self, volumes, rainfall_mm, model, capacities_m3):
        capacities = np.asarray(capacities_m3, dtype=float)
        if (
            capacities.shape != (self.road_count,) or not np.isfinite(capacities).all()
            or (capacities < 0).any()
        ):
            raise ValueError("Road capacities must be a finite nonnegative vector in input road order.")
        depths = np.array([
            curve_number_runoff_mm(
                rainfall_mm, cn,
                initial_abstraction_ratio=model.initial_abstraction_ratio_for(surface_class),
            ) / 1000
            for surface_class, cn in (
                ("street", model.street_curve_number),
                ("sewered_street", model.sewered_street_curve_number),
            )
        ])
        runoff = self.areas_m2 * depths[self.sewered.astype(int)]
        captured = np.minimum(runoff, capacities[self.road_indices] * self.capacity_weights)
        totals = np.bincount(self.leaf_ids, weights=captured)
        for leaf, volume in volumes.items():
            if leaf < len(totals) and totals[leaf] > volume + 1e-10 * max(volume, 1):
                raise RuntimeError("Road capture exceeds the watershed's generated runoff.")
        adjusted = {
            leaf: max(volume - (totals[leaf] if leaf < len(totals) else 0), 0)
            for leaf, volume in volumes.items()
        }
        return adjusted, float(captured.sum())
