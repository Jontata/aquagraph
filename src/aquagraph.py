from pathlib import Path

import numpy as np
from numpy.typing import NDArray


class Aquagraph:
    """Interface for initializing a terrain model and simulating rainfall."""

    def __init__(
        self,
        *,
        topography: str | Path,
        simulation_boundaries: str | Path | None = None,
        land_cover: str | Path,
        soil_properties: str | Path,
        runoff_functions: str | Path | None = None,
    ) -> None:
        """Store input paths; terrain preprocessing is not implemented yet.

        Without simulation_boundaries, the domain is the full topography extent with all edges open.
        """
        self.topography = Path(topography)
        self.simulation_boundaries = Path(simulation_boundaries) if simulation_boundaries is not None else None
        self.land_cover = Path(land_cover)
        self.soil_properties = Path(soil_properties)
        self.runoff_functions = Path(runoff_functions) if runoff_functions is not None else None

    # Input for Interventions -> Polygon and how much water is removed per sqm
    def simulate(self, rainfall_mm: float) -> NDArray[np.float32]:
        """Return finite, non-negative float32 depths in metres on the full topography grid."""
        raise NotImplementedError("Aquagraph rainfall simulation is not implemented yet.")