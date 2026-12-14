from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from depression_map import WaterAdditionResult, WaterSimulation
from infiltration import add_surface_areas, create_surface_mapping, load_runoff_model
from utils.prepare_depression_map import prepare_depression_map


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
        prepared = prepare_depression_map(
            terrain_topography, surface_topography, self.land_cover,
            simulation_boundaries=simulation_boundaries,
            minimum_volume_m3=mimimum_depression_volume_m3,
        )
        surface_mapping = create_surface_mapping(
            self.land_cover, self.soil_properties,
            transform=prepared.transform, crs=prepared.crs,
            valid_mask=prepared.depression_map.valid_mask,
            sewer_catchments=self.sewer_catchments,
        )
        self.depression_map = add_surface_areas(prepared.depression_map, surface_mapping)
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
        """
        graph = self.depression_map.capacity_graph
        volumes = self._runoff_model.leaf_volumes_m3(graph, rainfall_mm)
        simulation = WaterSimulation(graph)
        result = simulation.add_water(volumes)
        depths = simulation.render_depths()
        self.last_simulation = result
        return depths
