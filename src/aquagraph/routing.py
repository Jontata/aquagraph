"""Volume-only fill/spill/merge state on a precomputed capacity graph."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .rendering import render_depths
from .terrain.capacity import CapacityGraph


@dataclass(frozen=True)
class NodeWaterState:
    """Pool and hidden volumes include descendants; sum active nodes only.

    spillover_m3 is this call's transfer across the node's spill connection.
    Transfers can pass through several nodes and must not be summed as loss.
    Inactive parents/children have no independent water-surface level.
    stored_volume_m3 is modeled pool water only; hidden_retained_volume_m3
    is separate hillside storage and does not affect the water level.
    """

    node_id: int
    active: bool
    stored_volume_m3: float
    water_level_m: float | None
    spillover_m3: float
    hidden_retained_volume_m3: float = 0.0


@dataclass(frozen=True)
class WaterAdditionResult:
    """Event/batch accounting; retained_volume_m3 includes hidden hillside water."""

    capacity_graph: CapacityGraph
    nodes: tuple[NodeWaterState, ...]
    added_volume_m3: float
    retained_volume_m3: float
    exterior_outflow_m3: float
    cumulative_added_volume_m3: float
    cumulative_exterior_outflow_m3: float
    hidden_retained_volume_m3: float = 0.0


class WaterSimulation:
    """Add water to leaf IDs, including leaves under already-merged parents.

    No rainfall, infiltration, travel times or discharge rates are modeled.
    All pools start empty. Spill routing is instantaneous; exterior loss is
    permanent. Positive batches are processed in ascending leaf-ID order.
    """

    def __init__(self, capacity_graph: CapacityGraph) -> None:
        self.capacity_graph = capacity_graph
        self._incremental_volume = np.zeros(len(capacity_graph.nodes), dtype=np.float64)
        self._active = np.zeros(len(capacity_graph.nodes), dtype=bool)
        self._active[:capacity_graph.leaf_count] = True
        self._hidden_capacity = np.array([
            node.hidden_storage_capacity_m3
            for node in capacity_graph.nodes[:capacity_graph.leaf_count]
        ], dtype=np.float64)
        if not np.isfinite(self._hidden_capacity).all() or np.any(self._hidden_capacity < 0):
            raise ValueError("Hidden storage capacities must be finite and nonnegative.")
        self._hidden_volume = np.zeros(capacity_graph.leaf_count, dtype=np.float64)
        self._added_volume = 0.0
        self._exterior_outflow = 0.0

    def _active_pool(self, leaf_id: int) -> int:
        node_id = leaf_id
        while not self._active[node_id - 1]:
            node_id = self.capacity_graph.node(node_id).parent_id
            if node_id == 0:
                raise RuntimeError("Leaf has no active capacity pool.")
        return node_id

    def _available_volume(self, node_id: int) -> float:
        node = self.capacity_graph.node(node_id)
        return node.capacity_m3 - node.minimum_volume_m3 - self._incremental_volume[node_id - 1]

    def _merge_ready_parents(self, node_id: int) -> int:
        while True:
            node = self.capacity_graph.node(node_id)
            if node.parent_id == 0:
                return node_id
            parent = self.capacity_graph.node(node.parent_id)
            if parent.children is None:
                raise RuntimeError("A merge parent must have two children.")
            if not all(
                self._active[child - 1] and self._available_volume(child) == 0
                for child in parent.children
            ):
                return node_id
            for child in parent.children:
                self._active[child - 1] = False
            self._active[parent.node_id - 1] = True
            node_id = parent.node_id

    def add_water(self, volumes_m3: Mapping[int, float]) -> WaterAdditionResult:
        """Return the capacity graph and a snapshot after routing this batch.

        Inputs must be finite nonnegative m3 keyed by existing leaf IDs.
        Invalid batches are rejected before modifying state. Existing state
        persists between calls; creating another WaterSimulation starts dry.
        Direct leaf inputs fill that catchment's hidden hillside storage first.
        Inter-pool spill bypasses hillside storage, which is not on its flow path.
        """
        additions = []
        for leaf_id, volume in volumes_m3.items():
            if (
                isinstance(leaf_id, (bool, np.bool_))
                or not isinstance(leaf_id, (int, np.integer))
                or not 1 <= leaf_id <= self.capacity_graph.leaf_count
            ):
                raise ValueError("Water additions must reference existing leaf watershed IDs.")
            value = float(volume)
            if not np.isfinite(value) or value < 0:
                raise ValueError("Added water volumes must be finite and nonnegative.")
            additions.append((int(leaf_id), value))
        total_added = math.fsum(value for _, value in additions)
        if not math.isfinite(total_added + self._added_volume):
            raise ValueError("Cumulative added water volume must remain finite.")
        spillover = np.zeros(len(self.capacity_graph.nodes), dtype=np.float64)
        exterior = 0.0
        for leaf_id, amount in sorted(additions):
            index = leaf_id - 1
            available_hidden = self._hidden_capacity[index] - self._hidden_volume[index]
            if amount >= available_hidden:
                self._hidden_volume[index] = self._hidden_capacity[index]
                amount -= available_hidden
            else:
                self._hidden_volume[index] += amount
                amount = 0.0
            while amount > 0:
                node_id = self._active_pool(leaf_id)
                node = self.capacity_graph.node(node_id)
                available = self._available_volume(node_id)
                if amount >= available:
                    self._incremental_volume[node_id - 1] = node.capacity_m3 - node.minimum_volume_m3
                    amount -= available
                else:
                    self._incremental_volume[node_id - 1] += amount
                    amount = 0.0
                merged = self._merge_ready_parents(node_id)
                if amount == 0:
                    break
                if merged != node_id:
                    continue
                spillover[node_id - 1] += amount
                target = node.spill_target_leaf_id
                if target == 0:
                    exterior += amount
                    break
                if self._active_pool(target) == node_id:
                    raise RuntimeError("A pool's spill must lead to another active pool.")
                leaf_id = target
        self._added_volume += total_added
        self._exterior_outflow += exterior
        return self._snapshot(spillover, total_added, exterior)

    def snapshot(self) -> WaterAdditionResult:
        """Current state without adding water; per-call transfers are zero."""
        return self._snapshot(np.zeros(len(self.capacity_graph.nodes)), 0.0, 0.0)

    def _snapshot(
        self, spillover: NDArray[np.float64], added: float, exterior: float,
    ) -> WaterAdditionResult:
        volumes = self._incremental_volume.copy()
        hidden = np.zeros(len(self.capacity_graph.nodes), dtype=np.float64)
        hidden[:self.capacity_graph.leaf_count] = self._hidden_volume
        states = []
        for node in self.capacity_graph.nodes:
            index = node.node_id - 1
            if node.children is not None:
                volumes[index] += sum(volumes[child - 1] for child in node.children)
                hidden[index] = sum(hidden[child - 1] for child in node.children)
            active = bool(self._active[index])
            level = None
            if active:
                incremental = self._incremental_volume[index]
                # Re-adding the minimum to (capacity - minimum) can overshoot by an ULP.
                volume = (
                    node.capacity_m3
                    if incremental == node.capacity_m3 - node.minimum_volume_m3
                    else node.minimum_volume_m3 + incremental
                )
                level = self.capacity_graph.storage_curve(node.node_id).level_for_volume(
                    volume,
                )
            states.append(NodeWaterState(
                node.node_id, active, float(volumes[index]), level, float(spillover[index]),
                float(hidden[index]),
            ))
        hidden_retained = math.fsum(self._hidden_volume)
        retained = math.fsum((math.fsum(self._incremental_volume), hidden_retained))
        if not math.isclose(
            retained + self._exterior_outflow, self._added_volume, rel_tol=1e-10, abs_tol=1e-9,
        ):
            raise RuntimeError("Water-volume accounting failed to conserve mass.")
        return WaterAdditionResult(
            self.capacity_graph, tuple(states), added, retained, exterior,
            self._added_volume, self._exterior_outflow,
            hidden_retained,
        )

    def render_depths(self) -> NDArray[np.float32]:
        """Render the current state; use rendering.render_depths for a saved result."""
        return render_depths(self.snapshot())
