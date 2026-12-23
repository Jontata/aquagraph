from pathlib import Path
from dataclasses import replace
from functools import cached_property
import math
import pickle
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
from .capture import CaptureSites
from .interventions import PondInterventions
from .evaluation import Evaluation, LayoutEvaluator
from .preparation.surfaces import soil_classes

if TYPE_CHECKING:
    import geopandas as gpd

SAVE_FORMAT = 6  # Bump when saved classes or engine registrations change.
EVENT_STATE = (
    "_evaluator", "last_simulation", "last_captured_volume_m3",
    "last_generated_volume_m3", "last_stored_volume_m3",
)


class Aquagraph:
    """Interface for initializing a terrain model and simulating rainfall."""

    def __init__(
        self,
        inputs: LandscapeInputs,
        *,
        simulation_boundaries: "str | Path | gpd.GeoDataFrame | None" = None,
        runoff_functions: str | Path | None = None,
        minimum_depression_volume_m3: float = 1.0,
        observations: "gpd.GeoDataFrame | None" = None,
        capture_sites: "gpd.GeoDataFrame | None" = None,
        storage_sites: "gpd.GeoDataFrame | None" = None,
        transfer_sites: "gpd.GeoDataFrame | None" = None,
        retain_raster: bool = True,
        depth_dtype: type[np.floating] = np.float32,
    ) -> None:
        """Prepare catchments in memory, retaining no source elevation arrays.

        depth_dtype, np.float32 or np.float16, is the dtype of every stored or returned depth.
        observations are Point geometries; outputs follow their input row order.
        capture_sites are polygons (optional nominal surface_area in m2) where capture
        elements can sit; simulate and evaluate take their capacities in row order.
        storage_sites are Points; transfer_sites are two-vertex source/destination
        LineStrings. Both take event-volume capacities in input row order.
        simulation_boundaries selects catchments after full-DEM analysis, retaining
        upstream spill/merge dependencies and all explicitly registered features.
        """
        self.depth_dtype = as_depth_dtype(depth_dtype)
        self.runoff_functions = Path(runoff_functions) if runoff_functions is not None else None
        self.minimum_depression_volume_m3 = minimum_depression_volume_m3
        self._runoff_model = load_runoff_model(self.runoff_functions)
        if inputs.soil is not None:
            missing = set(inputs.soil["soil_class"]) - self._runoff_model.soil_curve_numbers.keys()
            if missing:
                raise ValueError(f"Soil classes have no runoff curve number: {sorted(missing)}.")
        prepared = prepare_landscape(
            inputs,
            simulation_boundaries=simulation_boundaries,
            minimum_volume_m3=minimum_depression_volume_m3,
            depth_dtype=self.depth_dtype,
            keep_flow_paths=capture_sites is not None,
            required_features=tuple(
                features for features in (observations, capture_sites, storage_sites, transfer_sites)
                if features is not None
            ),
        )
        self.depression_map = prepared.depression_map
        self.transform = prepared.transform
        self.crs = prepared.crs
        self.source_shape = prepared.source_shape
        self.pixel_area_m2 = self.depression_map.pixel_area_m2
        self.observations = Observations.compile(observations, prepared) if observations is not None else None
        self.capture_sites = (
            CaptureSites.compile(capture_sites, prepared, soil_classes(inputs.soil))
            if capture_sites is not None else None
        )
        self.pond_interventions = PondInterventions.compile(storage_sites, transfer_sites, prepared)
        if not retain_raster and self.observations is None:
            raise ValueError("Graph-only mode requires registered observations (which may be empty).")
        self.capacity_graph = self.depression_map.capacity_graph
        if not retain_raster:
            self.capacity_graph = replace(self.capacity_graph, leaf_labels=None, ground_elevation_m=None)
            self.depression_map = None
        self._clear_event_state()

    def save(self, path: str | Path) -> None:
        """Pickle a graph-only engine without its event state; unpickling runs code, so load only your own files."""
        if self.depression_map is not None:
            raise ValueError("Only graph-only engines (retain_raster=False) can be saved.")
        state = {key: value for key, value in self.__dict__.items() if key not in EVENT_STATE}
        with open(path, "wb") as file:
            pickle.dump({"format": SAVE_FORMAT, "state": state}, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "Aquagraph":
        with open(path, "rb") as file:
            saved = pickle.load(file)
        if not isinstance(saved, dict) or saved.get("format") != SAVE_FORMAT:
            raise ValueError(f"{path} was not saved by this aquagraph version; prepare the engine and save it again.")
        engine = cls.__new__(cls)
        engine.__dict__.update(saved["state"])
        engine._clear_event_state()
        return engine

    def _clear_event_state(self) -> None:
        self.last_simulation: WaterAdditionResult | None = None
        self.last_captured_volume_m3 = 0.0
        self.last_generated_volume_m3 = 0.0
        self.last_stored_volume_m3 = 0.0

    def simulate(
        self, rainfall_mm: float, *, flow_through_m3=None, footprint_m3=None,
        storage_m3=None, transfer_m3=None,
    ) -> NDArray[np.float32] | NDArray[np.float16]:
        """Approximate one event's peak flood state; return depths in metres.

        Caller supplies rainfall depth in mm; no event or return period is sampled.
        Starts dry, using class/sewer-specific CNs and instantaneous fill/spill/merge.
        Raster NoData stays NaN; registered points return a 1D depth vector.
        No pond emptying or time stepping is modeled. flow_through_m3 and
        footprint_m3 are capture capacities per site (capture.CaptureSites);
        either routes the event through the capture elements.
        storage_m3 and transfer_m3 are per-site event budgets for registered pond
        interventions; transfers precede hidden storage and surface filling.
        last_simulation records the latest successful event's
        ponded volumes and spill/outflow transfers, without caching depths.
        """
        graph = self.depression_map.capacity_graph if self.depression_map is not None else self.capacity_graph
        if flow_through_m3 is None and footprint_m3 is None:
            volumes = self._runoff_model.leaf_volumes_m3(graph, rainfall_mm)
            generated = math.fsum(volumes.values())
            captured = 0.0
            result = WaterSimulation(
                graph, pond_interventions=self.pond_interventions,
                storage_m3=storage_m3, transfer_m3=transfer_m3,
            ).add_water(volumes)
        else:
            sites = self._sites()
            flow_through = sites.site_vector(flow_through_m3, "flow_through_m3")
            runoff = sites.runoff(self._class_depths_m(rainfall_mm))
            direct, entering, footprint = sites.inflows(runoff, sites.site_vector(footprint_m3, "footprint_m3"))
            generated = runoff.generated_m3
            simulation = WaterSimulation(
                graph, sites.elements, flow_through[sites.element_sites] * sites.capacity_weights,
                pond_interventions=self.pond_interventions,
                storage_m3=storage_m3, transfer_m3=transfer_m3,
            )
            result = simulation.add_water(
                {leaf: float(direct[leaf]) for leaf in range(1, graph.leaf_count + 1)}, entering,
            )
            captured = math.fsum(footprint) + result.captured_volume_m3
        if self.observations is not None:
            depths = self.observations.depths(result, depth_dtype=self.depth_dtype)
        else:
            depths = render_depths(result, depth_dtype=self.depth_dtype)
        self.last_simulation = result
        self.last_captured_volume_m3 = captured
        self.last_generated_volume_m3 = generated
        self.last_stored_volume_m3 = result.stored_volume_m3
        return depths

    def evaluate(
        self, rainfall_mm: float, *, flow_through_m3=None, footprint_m3=None,
        storage_m3=None, transfer_m3=None,
    ) -> Evaluation:
        """simulate's event on the compiled replay, for evaluating many layouts (e.g. RL steps).

        Returns water depth per observation point (empty without observations) and the generated,
        captured, hidden-storage, ponded and outflow volumes; renders no raster
        and records no last_simulation.
        Ponds match simulate's float for float when both get capacities or neither does (with
        capacities, runoff is summed per site and class, which differs in the last bits). Runoff
        is cached per rainfall depth, and the replay reuses its buffers: do not evaluate on one
        engine from two threads at once.
        """
        return self._evaluator.evaluate(
            rainfall_mm, flow_through_m3, footprint_m3,
            storage_m3=storage_m3, transfer_m3=transfer_m3,
        )

    @cached_property
    def _evaluator(self) -> LayoutEvaluator:
        return LayoutEvaluator(
            self.capacity_graph, self._runoff_model, self.observations, self.capture_sites, self.depth_dtype,
            self.pond_interventions,
        )

    def _sites(self) -> CaptureSites:
        if self.capture_sites is None:
            raise ValueError("Capture capacities require capture_sites at initialization.")
        return self.capture_sites

    def _class_depths_m(self, rainfall_mm: float) -> NDArray[np.float64]:
        """Runoff depth per capture-site class (capture.CLASS_CODES, then soil classes)."""
        depths = self._runoff_model.class_depths_mm(rainfall_mm, self._sites().soil_classes)
        return np.array(depths) / 1000
