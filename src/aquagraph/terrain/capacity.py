"""Static capacities of retained and merged depressions, with error-bounded level-volume curves."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .._kernels.capacity import (
    CURVE_ERROR_BOUND,
    CURVE_NOT_INCREASING,
    leaf_level_distributions,
    merge_distributions,
    level_volume_curve,
)
from .._kernels.grid import adjacent_label_pairs


@dataclass(frozen=True)
class SpillConnection:
    """Lowest saddle between two leaf catchments; leaf 0 drains outside."""

    leaf_a: int
    leaf_b: int
    elevation_m: float
    point_a: tuple[int, int]
    point_b: tuple[int, int]


@dataclass(frozen=True)
class SurfaceAreas:
    """Catchment areas in m2; sewered areas are subsets of house/street/paved totals."""

    house_area_m2: float
    street_area_m2: float
    soil_areas_m2: dict[str, float]
    unknown_area_m2: float
    sewered_house_area_m2: float = 0.0
    sewered_street_area_m2: float = 0.0
    paved_area_m2: float = 0.0
    sewered_paved_area_m2: float = 0.0

    @property
    def nonsewered_house_area_m2(self) -> float:
        return self.house_area_m2 - self.sewered_house_area_m2

    @property
    def nonsewered_street_area_m2(self) -> float:
        return self.street_area_m2 - self.sewered_street_area_m2

    @property
    def total_area_m2(self) -> float:
        return math.fsum((
            self.house_area_m2, self.street_area_m2, self.paved_area_m2, self.unknown_area_m2,
            *self.soil_areas_m2.values(),
        ))


@dataclass(frozen=True)
class CapacityNode:
    """A leaf or binary merged depression; parent 0 denotes draining outside.

    capacity_m3 includes child capacity, rather than adding to it.
    A parent's minimum_volume_m3 is its children's combined capacity.
    Merge and split levels are identical (minimum_level_m for a parent).
    """

    node_id: int
    parent_id: int
    children: tuple[int, int] | None
    minimum_level_m: float
    spill_level_m: float
    minimum_volume_m3: float
    capacity_m3: float
    spill_connection_id: int
    spill_source_leaf_id: int
    spill_target_leaf_id: int
    curve_error_m: float
    surface_areas: SurfaceAreas | None = None


@dataclass(frozen=True)
class LevelVolumeCurve:
    """Views into shared samples; interpolation error is bounded in level."""

    volume_m3: NDArray[np.float64]
    level_m: NDArray[np.float64]

    def level_for_volume(self, volume_m3: float) -> float:
        if (
            not np.isfinite(volume_m3)
            or volume_m3 < self.volume_m3[0] or volume_m3 > self.volume_m3[-1]
        ):
            raise ValueError("Volume is outside this depression's level-volume curve.")
        return float(np.interp(volume_m3, self.volume_m3, self.level_m))


@dataclass(frozen=True)
class CapacityGraph:
    """Node IDs are 1-based; leaves retain catchment IDs, 0 is the outside."""

    nodes: tuple[CapacityNode, ...]
    connections: tuple[SpillConnection, ...]
    leaf_count: int
    curve_offsets: NDArray[np.int64]
    curve_volume_m3: NDArray[np.float64]
    curve_level_m: NDArray[np.float64]
    leaf_labels: NDArray[np.uint16] | NDArray[np.uint32] | None
    ground_elevation_m: NDArray[np.float32] | None
    maximum_level_error_m: float = 0.01

    def node(self, node_id: int) -> CapacityNode:
        if not isinstance(node_id, (int, np.integer)) or not 1 <= node_id <= len(self.nodes):
            raise ValueError("Unknown capacity node ID.")
        return self.nodes[node_id - 1]

    def level_volume_curve(self, node_id: int) -> LevelVolumeCurve:
        self.node(node_id)
        start, stop = self.curve_offsets[node_id - 1:node_id + 1]
        return LevelVolumeCurve(self.curve_volume_m3[start:stop], self.curve_level_m[start:stop])

    def maximum_leaf_levels_m(self) -> NDArray[np.float64]:
        """Maximum pond levels after all ancestor merges; entry 0 is NaN."""
        return _top_spill_levels(
            [node.parent_id for node in self.nodes],
            [node.spill_level_m for node in self.nodes],
            self.leaf_count,
        )


def _boundary_connections(
    elevation: NDArray[np.float32] | NDArray[np.float64],
    labels: NDArray[np.uint16] | NDArray[np.uint32],
    leaf_count: int,
) -> tuple[SpillConnection, ...]:
    width = elevation.shape[1]
    crossings = adjacent_label_pairs(elevation.reshape(-1), labels.reshape(-1), width, leaf_count + 1)
    return tuple(
        SpillConnection(low, high, saddle, divmod(low_cell, width), divmod(high_cell, width))
        for low, high, saddle, low_cell, high_cell in zip(*(values.tolist() for values in crossings))
    )


def _top_spill_levels(
    parents: list[int], spill_levels: list[float], leaf_count: int,
) -> NDArray[np.float64]:
    """Spill level of each leaf's topmost ancestor, indexed by leaf ID; entry 0 is NaN."""
    top_levels = [0.0] * len(parents)
    for index in range(len(parents) - 1, -1, -1):
        parent = parents[index]
        top_levels[index] = spill_levels[index] if parent == 0 else top_levels[parent - 1]
    return np.array([np.nan, *top_levels[:leaf_count]], dtype=np.float64)


def build_capacity_graph(
    elevation: NDArray[np.float32] | NDArray[np.float64],
    leaf_labels: NDArray[np.uint16] | NDArray[np.uint32],
    *,
    pixel_area_m2: float,
) -> CapacityGraph:
    """Build over retained catchments, ignoring their small depressions.

    Geometry within each retained catchment is treated as one simple depression.
    Exact saddle events remain unrounded. Equal-height multiway connections
    become deterministic binary nodes with zero operating-level range.
    Components connected to the outside never become parents.
    """
    leaf_count = int(leaf_labels.max())
    connections = _boundary_connections(elevation, leaf_labels, leaf_count)
    roots = list(range(leaf_count + 1))
    component_node = list(range(leaf_count + 1))
    children: list[tuple[int, int] | None] = [None] * leaf_count
    parents = [0] * leaf_count
    minimum_levels = [0.0] * leaf_count
    spill_levels = [np.nan] * leaf_count
    spill_edges = [-1] * leaf_count
    spill_sources = [0] * leaf_count
    spill_targets = [0] * leaf_count

    def root(index: int) -> int:
        while roots[index] != index:
            roots[index] = roots[roots[index]]
            index = roots[index]
        return index

    def finish(node_id: int, parent_id: int, edge_id: int, source: int, target: int) -> None:
        parents[node_id - 1] = parent_id
        spill_levels[node_id - 1] = connections[edge_id].elevation_m
        spill_edges[node_id - 1] = edge_id
        spill_sources[node_id - 1], spill_targets[node_id - 1] = source, target

    for edge_id, edge in enumerate(connections):
        ra, rb = root(edge.leaf_a), root(edge.leaf_b)
        if ra == rb:
            continue
        if ra == 0 or rb == 0:
            absorbed = rb if ra == 0 else ra
            source, target = (
                (edge.leaf_b, edge.leaf_a) if ra == 0 else (edge.leaf_a, edge.leaf_b)
            )
            finish(component_node[absorbed], 0, edge_id, source, target)
            roots[absorbed] = 0
        else:
            left, right = component_node[ra], component_node[rb]
            node_id = len(children) + 1
            finish(left, node_id, edge_id, edge.leaf_a, edge.leaf_b)
            finish(right, node_id, edge_id, edge.leaf_b, edge.leaf_a)
            children.append((min(left, right), max(left, right)))
            parents.append(0)
            minimum_levels.append(edge.elevation_m)
            spill_levels.append(np.nan)
            spill_edges.append(-1)
            spill_sources.append(0)
            spill_targets.append(0)
            roots[rb] = ra
            component_node[ra] = node_id
    if any(root(index) != 0 for index in range(1, leaf_count + 1)):
        raise RuntimeError("A capacity-graph component has no outlet to the outside.")

    offsets, all_levels, all_frequencies, lowest = leaf_level_distributions(
        elevation.reshape(-1), leaf_labels.reshape(-1),
        _top_spill_levels(parents, spill_levels, leaf_count),
    )
    minimum_levels[:leaf_count] = lowest[1:].tolist()
    distributions: dict[int, tuple[NDArray[np.float64], NDArray[np.int64]]] = {
        leaf: (
            all_levels[offsets[leaf]:offsets[leaf + 1]],
            all_frequencies[offsets[leaf]:offsets[leaf + 1]],
        )
        for leaf in range(1, leaf_count + 1)
    }

    nodes = []
    curve_volumes, curve_levels = [], []
    curve_offsets = [0]
    for index, pair in enumerate(children):
        node_id = index + 1
        baseline = 0.0
        if pair is not None:
            distributions[node_id] = merge_distributions(
                *distributions.pop(pair[0]), *distributions.pop(pair[1]),
            )
            baseline = nodes[pair[0] - 1].capacity_m3 + nodes[pair[1] - 1].capacity_m3
        low, high = minimum_levels[index], spill_levels[index]
        if not np.isfinite(high) or high < low:
            raise RuntimeError("Invalid capacity-node operating range.")
        status, compressed_v, compressed_h, error = level_volume_curve(
            *distributions[node_id], low, high, baseline, float(pixel_area_m2),
        )
        if status == CURVE_NOT_INCREASING:
            raise RuntimeError("Invalid level-volume curve: volumes must be finite and strictly increasing.")
        if status == CURVE_ERROR_BOUND:
            raise RuntimeError("Level-volume-curve interpolation exceeded the 1 cm error bound.")
        curve_volumes.append(compressed_v)
        curve_levels.append(compressed_h)
        curve_offsets.append(curve_offsets[-1] + compressed_v.size)
        nodes.append(CapacityNode(
            node_id, parents[index], pair, low, high, baseline, float(compressed_v[-1]),
            spill_edges[index], spill_sources[index], spill_targets[index], error,
        ))
        if parents[index] == 0:
            distributions.pop(node_id)
    del all_levels, all_frequencies
    with np.errstate(over="raise"):
        ground = elevation.astype(np.float32, copy=True)
    return CapacityGraph(
        tuple(nodes), connections, leaf_count, np.array(curve_offsets, dtype=np.int64),
        np.concatenate(curve_volumes) if curve_volumes else np.array([], dtype=np.float64),
        np.concatenate(curve_levels) if curve_levels else np.array([], dtype=np.float64),
        leaf_labels, ground,
    )
