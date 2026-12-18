"""Repeated events on one engine: the compiled replay with small results, for evaluating many layouts (RL steps)."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._kernels import replay as kernels
from .capture import CaptureSites, SiteRunoff
from .observations import Observations
from .replay import PackedGraph, ReplayState, add_water, check_status
from .runoff import CurveNumberRunoff
from .terrain.capacity import CapacityGraph

RUNOFF_CACHE_SIZE = 64  # rainfall depths; the RL environment draws 40


@dataclass(frozen=True)
class Evaluation:
    """One event: the deepest water per observation and its volumes in m3.

    generated = captured + retained + exterior; captured counts footprint and flow-through capture.
    """

    depths_m: NDArray[np.float32] | NDArray[np.float16]
    generated_m3: float
    captured_m3: float
    retained_m3: float
    exterior_m3: float


class LayoutEvaluator:
    """Runs events on packed arrays with reusable buffers, so one evaluator must not run from two threads at once.

    Runoff is cached for up to RUNOFF_CACHE_SIZE rainfall depths, dropping the oldest.
    Pools fill, spill and merge exactly as in WaterSimulation (same order, same floats); no per-node snapshots or
    rasters are built.
    """

    def __init__(
        self, graph: CapacityGraph, runoff_model: CurveNumberRunoff, observations: Observations | None,
        sites: CaptureSites | None, depth_dtype: np.dtype,
    ) -> None:
        self.graph, self.runoff_model, self.sites, self.depth_dtype = graph, runoff_model, sites, depth_dtype
        self.packed = PackedGraph.of(graph, sites.elements if sites is not None else None)
        self.state = ReplayState.dry(self.packed)
        if observations is None:
            observations = Observations(0, *(np.empty(0, dtype) for dtype in (np.intp, np.intp, float)))
        observed, slots = np.unique(observations.leaf_ids, return_inverse=True)
        slots = slots.astype(np.int64) - (observed[0] == 0 if observed.size else 0)
        self._observed_leaves = observed[observed > 0].astype(np.int64)
        self._pair_slots = np.where(observations.leaf_ids > 0, slots, -1).astype(np.int64)
        self._pair_ground = np.asarray(observations.ground_m, dtype=np.float64)
        self._pair_outputs = np.asarray(observations.output_indices, dtype=np.int64)
        self._levels = np.empty(self._observed_leaves.size)
        self._depths = np.empty(observations.count)
        self._runoff: dict[tuple[float, bool], tuple[SiteRunoff, float]] = {}

    def _event_runoff(self, rainfall_mm: float, by_site: bool) -> tuple[SiteRunoff, float]:
        """Runoff per leaf as simulate computes it without capacities, or by site (by_site), and its total."""
        if isinstance(rainfall_mm, bool) or not (np.isfinite(rainfall_mm) and rainfall_mm >= 0):
            raise ValueError("rainfall_mm must be a finite nonnegative number.")
        key = (float(rainfall_mm), by_site)
        if key not in self._runoff:
            if by_site:
                depths = self.runoff_model.class_depths_mm(key[0], self.sites.soil_classes)
                runoff = self.sites.runoff(np.array(depths) / 1000)
                generated = runoff.generated_m3
            else:
                volumes = self.runoff_model.leaf_volumes_m3(self.graph, key[0])
                direct = np.zeros(self.graph.leaf_count + 1)
                direct[list(volumes)] = list(volumes.values())
                runoff = SiteRunoff(direct, np.empty(0), np.empty((0, 0)))
                generated = math.fsum(volumes.values())
            if len(self._runoff) == RUNOFF_CACHE_SIZE:
                del self._runoff[next(iter(self._runoff))]
            self._runoff[key] = runoff, generated
        return self._runoff[key]

    def evaluate(
        self, rainfall_mm: float, flow_through_m3: ArrayLike | None = None, footprint_m3: ArrayLike | None = None,
    ) -> Evaluation:
        """Without capacities, runoff per leaf, as simulate without capacities; with either, per site and class."""
        by_site = flow_through_m3 is not None or footprint_m3 is not None
        if by_site and self.sites is None:
            raise ValueError("Capture capacities require capture_sites at initialization.")
        runoff, generated = self._event_runoff(rainfall_mm, by_site)
        if not by_site:
            direct, entering, footprint_captured, capacities = runoff.direct_m3, None, np.empty(0), None
        else:
            flow_through = self.sites.site_vector(flow_through_m3, "flow_through_m3")
            footprint = self.sites.site_vector(footprint_m3, "footprint_m3")
            direct, entering, footprint_captured = self.sites.inflows(runoff, footprint)
            capacities = flow_through[self.sites.element_sites] * self.sites.capacity_weights
        self.state.reset(self.packed, capacities)
        exterior, captured = add_water(self.packed, self.state, direct, entering)
        captured += footprint_captured.sum()
        retained = float(self.state.incremental_m3.sum())
        if not math.isclose(captured + retained + exterior, generated, rel_tol=1e-9, abs_tol=1e-9):
            raise RuntimeError("Water-volume accounting failed to conserve mass.")
        packed = self.packed
        check_status(kernels.observation_depths(
            self._observed_leaves, self._pair_slots, self._pair_ground, self._pair_outputs, packed.parent,
            packed.capacity_m3, packed.minimum_volume_m3, packed.curve_offsets, packed.curve_volume_m3,
            packed.curve_level_m, self.state.incremental_m3, self.state.active, self._levels, self._depths,
        ))
        with np.errstate(over="raise"):
            depths = self._depths.astype(self.depth_dtype)
        return Evaluation(depths, generated, float(captured), retained, float(exterior))
