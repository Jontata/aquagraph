from pathlib import Path

import numpy as np
from numpy.typing import NDArray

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
        mimimum_depression_volume_m3: float = 1.0,
    ) -> None:
        """Prepare watersheds in memory, retaining no source elevation arrays."""
        self.land_cover = Path(land_cover)
        self.soil_properties = Path(soil_properties)
        self.runoff_functions = Path(runoff_functions) if runoff_functions is not None else None
        self.mimimum_depression_volume_m3 = mimimum_depression_volume_m3
        prepared = prepare_depression_map(
            terrain_topography, surface_topography, self.land_cover,
            simulation_boundaries=simulation_boundaries,
            minimum_volume_m3=mimimum_depression_volume_m3,
        )
        self.depression_map = prepared.depression_map
        self.transform = prepared.transform
        self.crs = prepared.crs
        self.source_shape = prepared.source_shape
        self.pixel_area_m2 = self.depression_map.pixel_area_m2

    # Input for Interventions -> Polygon and how much water is removed per sqm
    def simulate(self, rainfall_mm: float) -> NDArray[np.float32]:
        """Use cached depression data; rainfall simulation is not implemented."""
        raise NotImplementedError("Aquagraph rainfall simulation is not implemented yet.")
