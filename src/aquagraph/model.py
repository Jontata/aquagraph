from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .config import load_runoff_model
from .preparation import prepare_landscape
from .rendering import render_depths
from .routing import WaterAdditionResult, WaterSimulation


class Aquagraph:
    """Interface for initializing a terrain model and simulating rainfall."""

    def __init__(
        self,
        *,
        terrain_topography: str | Path,
        surface_topography: str | Path,
        simulation_boundaries: str | Path | None = None,
        land_cover: str | Path,
        soil_properties: str | Path,
        runoff_functions: str | Path | None = None,
        sewer_catchments: str | Path | None = None,
        mimimum_depression_volume_m3: float = 1.0,
    ) -> None:
        """Prepare watersheds in memory, retaining no source elevation arrays."""
        self.land_cover = Path(land_cover)
        self.soil_properties = Path(soil_properties)
        self.sewer_catchments = Path(sewer_catchments) if sewer_catchments is not None else None
        self.runoff_functions = Path(runoff_functions) if runoff_functions is not None else None
        self.mimimum_depression_volume_m3 = mimimum_depression_volume_m3
        self._runoff_model = load_runoff_model(self.runoff_functions)
        self.last_simulation: WaterAdditionResult | None = None
        prepared = prepare_landscape(
            terrain_topography, surface_topography, self.land_cover,
            soil_properties=self.soil_properties,
            sewer_catchments=self.sewer_catchments,
            simulation_boundaries=simulation_boundaries,
            minimum_volume_m3=mimimum_depression_volume_m3,
        )
        self.depression_map = prepared.depression_map
        self.transform = prepared.transform
        self.crs = prepared.crs
        self.source_shape = prepared.source_shape
        self.pixel_area_m2 = self.depression_map.pixel_area_m2

    def simulate(self, rainfall_mm: float) -> NDArray[np.float32]:
        """Approximate one event's peak flood state; return depths in metres.

        Caller supplies rainfall depth in mm; no event or return period is sampled.
        Starts dry, using class/sewer-specific CNs and instantaneous fill/spill/merge.
        NoData stays NaN. No pond drainage, time stepping or interventions
        are modeled. last_simulation records the latest successful event's
        retained volumes and spill/exterior transfers, without caching depths.
        Catchment runoff fills hidden hillside storage before reaching pools;
        last_simulation.hidden_retained_volume_m3 reports that invisible water.
        """
        graph = self.depression_map.capacity_graph
        volumes = self._runoff_model.leaf_volumes_m3(graph, rainfall_mm)
        simulation = WaterSimulation(graph)
        result = simulation.add_water(volumes)
        depths = render_depths(result)
        self.last_simulation = result
        return depths
