from pathlib import Path
from dataclasses import replace
import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._kernels.rendering import as_depth_dtype
from .config import load_runoff_model
from .inputs import LandscapeInputs
from .preparation import prepare_landscape
from .rendering import render_depths
from .routing import WaterAdditionResult, WaterSimulation
from .observations import Observations
from .interventions import RoadCapture

if TYPE_CHECKING:
    import geopandas as gpd


class Aquagraph:
    """Interface for initializing a terrain model and simulating rainfall."""

    def __init__(
        self,
        inputs: LandscapeInputs,
        *,
        simulation_boundaries: str | Path | None = None,
        runoff_functions: str | Path | None = None,
        minimum_depression_volume_m3: float = 1.0,
        observations: "gpd.GeoDataFrame | None" = None,
        runoff_roads: "gpd.GeoDataFrame | None" = None,
        retain_raster: bool = True,
        depth_dtype: type[np.floating] = np.float32,
    ) -> None:
        """Prepare watersheds in memory, retaining no source elevation arrays.

        depth_dtype, np.float32 or np.float16, is the dtype of every stored or returned depth.
        """
        self.depth_dtype = as_depth_dtype(depth_dtype)
        self.runoff_functions = Path(runoff_functions) if runoff_functions is not None else None
        self.minimum_depression_volume_m3 = minimum_depression_volume_m3
        self._runoff_model = load_runoff_model(self.runoff_functions)
        if inputs.soil is not None:
            missing = set(inputs.soil["soil_class"]) - self._runoff_model.soil_curve_numbers.keys()
            if missing:
                raise ValueError(f"Soil classes have no runoff curve number: {sorted(missing)}.")
        self.last_simulation: WaterAdditionResult | None = None
        prepared = prepare_landscape(
            inputs,
            simulation_boundaries=simulation_boundaries,
            minimum_volume_m3=minimum_depression_volume_m3,
            depth_dtype=self.depth_dtype,
        )
        self.depression_map = prepared.depression_map
        self.transform = prepared.transform
        self.crs = prepared.crs
        self.source_shape = prepared.source_shape
        self.pixel_area_m2 = self.depression_map.pixel_area_m2
        self.observations = Observations.compile(observations, prepared) if observations is not None else None
        self.road_capture = RoadCapture.compile(runoff_roads, prepared) if runoff_roads is not None else None
        if not retain_raster and self.observations is None:
            raise ValueError("Graph-only mode requires registered observations (which may be empty).")
        self.capacity_graph = self.depression_map.capacity_graph
        if not retain_raster:
            self.capacity_graph = replace(self.capacity_graph, leaf_labels=None, ground_elevation_m=None)
            self.depression_map = None
        self.last_captured_volume_m3 = 0.0
        self.last_generated_volume_m3 = 0.0

    def simulate(
        self, rainfall_mm: float, *, road_capacities_m3=None,
    ) -> NDArray[np.float32] | NDArray[np.float16]:
        """Approximate one event's peak flood state; return depths in metres.

        Caller supplies rainfall depth in mm; no event or return period is sampled.
        Starts dry, using class/sewer-specific CNs and instantaneous fill/spill/merge.
        Raster NoData stays NaN; registered queries return a 1D depth vector.
        No pond drainage or time stepping is modeled. Road capacities capture
        only generated runoff on mapped street cells, before pool routing.
        last_simulation records the latest successful event's
        retained volumes and spill/exterior transfers, without caching depths.
        """
        graph = self.depression_map.capacity_graph if self.depression_map is not None else self.capacity_graph
        volumes = self._runoff_model.leaf_volumes_m3(graph, rainfall_mm)
        generated = math.fsum(volumes.values())
        captured = 0.0
        if road_capacities_m3 is not None:
            if self.road_capture is None:
                raise ValueError("Road capture requires runoff_roads at initialization.")
            volumes, captured = self.road_capture.apply(
                volumes, rainfall_mm, self._runoff_model, road_capacities_m3,
            )
        simulation = WaterSimulation(graph)
        result = simulation.add_water(volumes)
        if self.observations is not None:
            depths = self.observations.depths(result, depth_dtype=self.depth_dtype)
        else:
            depths = render_depths(result, depth_dtype=self.depth_dtype)
        self.last_simulation = result
        self.last_captured_volume_m3 = captured
        self.last_generated_volume_m3 = generated
        return depths
