"""Packed flat-array form of a capacity graph and its capture elements, and the compiled replay of WaterSimulation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._kernels import replay as kernels
from .routing import CaptureElements
from .terrain.capacity import CapacityGraph
from .interventions import PondInterventions

_ERRORS = {
    kernels.NO_ACTIVE_DEPRESSION: "Leaf has no active depression.",
    kernels.SPILL_INTO_ITSELF: "A pond's spill must lead to another active depression.",
    kernels.VOLUME_OFF_CURVE: "Volume is outside this depression's level-volume curve.",
    kernels.DEPTH_OVERFLOW: "A finite depth overflows depth_dtype.",
}


def check_status(status: int) -> None:
    """Raise as WaterSimulation does: ValueError off a level-volume curve, RuntimeError for a broken graph.

    FloatingPointError when a depth overflows depth_dtype.
    """
    if status == kernels.VOLUME_OFF_CURVE:
        raise ValueError(_ERRORS[status])
    if status == kernels.DEPTH_OVERFLOW:
        raise FloatingPointError(_ERRORS[status])
    if status != kernels.REPLAY_OK:
        raise RuntimeError(_ERRORS[status])


@dataclass(frozen=True)
class PackedGraph:
    """A CapacityGraph as flat arrays indexed by node ID (entry 0 is the outside), with its capture elements.

    Leaf L's elements are element_offsets[L] to element_offsets[L + 1] - 1, as in CaptureElements.
    """

    leaf_count: int
    parent: NDArray[np.int64]
    children: NDArray[np.int64]
    capacity_m3: NDArray[np.float64]
    minimum_volume_m3: NDArray[np.float64]
    spill_target: NDArray[np.int64]
    curve_offsets: NDArray[np.int64]
    curve_volume_m3: NDArray[np.float64]
    curve_level_m: NDArray[np.float64]
    spill_entry: NDArray[np.int64]
    element_offsets: NDArray[np.int64]
    element_destination: NDArray[np.int64]
    pond_interventions: PondInterventions

    @classmethod
    def of(
        cls, graph: CapacityGraph, capture: CaptureElements | None = None,
        pond_interventions: PondInterventions | None = None,
    ) -> "PackedGraph":
        nodes = graph.nodes
        size = len(nodes) + 1
        children = np.zeros((size, 2), dtype=np.int64)
        for node in nodes:
            if node.children is not None:
                children[node.node_id] = node.children
            elif node.node_id > graph.leaf_count:
                raise ValueError("A merge parent must have two children.")

        def column(values, dtype):
            return np.concatenate(([0], np.fromiter(values, dtype=dtype, count=len(nodes)))).astype(dtype)

        if capture is None:
            capture = CaptureElements(np.empty(0, np.int64), np.empty(0, np.int64), np.full(size, -1, np.int64))
        return cls(
            graph.leaf_count,
            column((node.parent_id for node in nodes), np.int64),
            children,
            column((node.capacity_m3 for node in nodes), np.float64),
            column((node.minimum_volume_m3 for node in nodes), np.float64),
            column((node.spill_target_leaf_id for node in nodes), np.int64),
            graph.curve_offsets, graph.curve_volume_m3, graph.curve_level_m,
            np.asarray(capture.spill_entries, dtype=np.int64),
            np.searchsorted(capture.leaf_ids, np.arange(graph.leaf_count + 2)).astype(np.int64),
            np.asarray(capture.destinations, dtype=np.int64),
            pond_interventions if pond_interventions is not None else PondInterventions.empty(graph.leaf_count),
        )

    @property
    def element_count(self) -> int:
        return self.element_destination.size


@dataclass
class ReplayState:
    """One simulation's state, like WaterSimulation's; spill_m3 holds the last batch's transfers."""

    incremental_m3: NDArray[np.float64]
    active: NDArray[np.bool_]
    spill_m3: NDArray[np.float64]
    remaining_m3: NDArray[np.float64]
    storage_remaining_m3: NDArray[np.float64]
    transfer_remaining_m3: NDArray[np.float64]
    stored_m3: float = 0.0

    @classmethod
    def dry(
        cls, graph: PackedGraph, element_capacities_m3: ArrayLike | None = None,
        *, storage_m3: ArrayLike | None = None, transfer_m3: ArrayLike | None = None,
    ) -> "ReplayState":
        """Empty ponds, and elements with their event capacities (zero by default)."""
        state = cls(
            np.zeros(graph.parent.size), np.zeros(graph.parent.size, dtype=bool), np.zeros(graph.parent.size),
            np.zeros(graph.element_count),
            np.empty(0), np.empty(0),
        )
        state.reset(graph, element_capacities_m3, storage_m3=storage_m3, transfer_m3=transfer_m3)
        return state

    def reset(
        self, graph: PackedGraph, element_capacities_m3: ArrayLike | None = None,
        *, storage_m3: ArrayLike | None = None, transfer_m3: ArrayLike | None = None,
    ) -> None:
        """Back to dry, reusing the arrays."""
        capacities = _volumes(element_capacities_m3, graph.element_count, "Element capacities")
        storage, transfers = graph.pond_interventions.capacities(storage_m3, transfer_m3)
        self.incremental_m3[:] = 0
        self.active[:] = False
        self.active[1:graph.leaf_count + 1] = True
        self.spill_m3[:] = 0
        self.remaining_m3[:] = capacities
        self.storage_remaining_m3 = storage
        self.transfer_remaining_m3 = transfers
        self.stored_m3 = 0.0


def _volumes(values: ArrayLike | None, count: int, name: str) -> NDArray[np.float64]:
    volumes = np.zeros(count) if values is None else np.asarray(values, dtype=np.float64)
    if volumes.shape != (count,) or not np.isfinite(volumes).all() or (volumes < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative, {count} values.")
    return volumes


def add_water(
    graph: PackedGraph, state: ReplayState, leaf_volumes_m3: ArrayLike, element_volumes_m3: ArrayLike | None = None,
) -> tuple[float, float]:
    """WaterSimulation.add_water on packed arrays; returns this batch's (outflow, captured volume).

    leaf_volumes_m3 has one volume per leaf ID plus an unused entry 0; element_volumes_m3 one per element.
    """
    leaf_volumes = _volumes(leaf_volumes_m3, graph.leaf_count + 1, "Leaf volumes (one per leaf ID plus entry 0)")
    element_volumes = _volumes(element_volumes_m3, graph.element_count, "Element volumes")
    if not np.isfinite(leaf_volumes.sum() + element_volumes.sum()):
        raise ValueError("A batch's added water volume must remain finite.")
    state.spill_m3[:] = 0
    outflow, captured, stored, status = kernels.replay(
        graph.parent, graph.children, graph.capacity_m3, graph.minimum_volume_m3, graph.spill_target,
        graph.spill_entry, graph.element_offsets, graph.element_destination,
        leaf_volumes, element_volumes, state.remaining_m3, state.incremental_m3, state.active, state.spill_m3,
        graph.pond_interventions.transfer_offsets, graph.pond_interventions.transfer_targets,
        state.storage_remaining_m3, state.transfer_remaining_m3,
    )
    check_status(status)
    state.stored_m3 += stored
    return outflow, captured


def pond_levels(graph: PackedGraph, state: ReplayState, leaves: ArrayLike) -> NDArray[np.float64]:
    """Pond level of the active depression holding each leaf ID."""
    leaves = np.asarray(leaves, dtype=np.int64)
    if ((leaves < 1) | (leaves > graph.leaf_count)).any():
        raise ValueError("Levels are only defined for existing leaf IDs.")
    levels = np.empty(leaves.size)
    check_status(kernels.pond_levels(
        leaves, graph.parent, graph.capacity_m3, graph.minimum_volume_m3, graph.curve_offsets,
        graph.curve_volume_m3, graph.curve_level_m, state.incremental_m3, state.active, levels,
    ))
    return levels
