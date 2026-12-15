"""Static binary pool capacities and error-bounded volume-to-level curves."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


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
    """Catchment areas in m2; sewered areas are subsets of house/street totals."""

    house_area_m2: float
    street_area_m2: float
    soil_areas_m2: dict[int, float]
    unknown_area_m2: float
    sewered_house_area_m2: float = 0.0
    sewered_street_area_m2: float = 0.0

    @property
    def nonsewered_house_area_m2(self) -> float:
        return self.house_area_m2 - self.sewered_house_area_m2

    @property
    def nonsewered_street_area_m2(self) -> float:
        return self.street_area_m2 - self.sewered_street_area_m2

    @property
    def total_area_m2(self) -> float:
        return math.fsum((
            self.house_area_m2, self.street_area_m2, self.unknown_area_m2,
            *self.soil_areas_m2.values(),
        ))


@dataclass(frozen=True)
class CapacityNode:
    """A leaf or binary merged pool; parent 0 denotes exterior drainage.

    capacity_m3 includes child storage, rather than adding to it.
    A parent's minimum_volume_m3 is its children's combined capacity.
    Merge and split levels are identical (minimum_level_m for a parent).
    hidden_storage_capacity_m3 is additional hillside storage, not included
    in capacity_m3 or the storage curve; parents sum their children's budget.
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
    hidden_storage_capacity_m3: float = 0.0


@dataclass(frozen=True)
class StorageCurve:
    """Views into shared samples; interpolation error is bounded in level."""

    volume_m3: NDArray[np.float64]
    level_m: NDArray[np.float64]

    def level_for_volume(self, volume_m3: float) -> float:
        if (
            not np.isfinite(volume_m3)
            or volume_m3 < self.volume_m3[0] or volume_m3 > self.volume_m3[-1]
        ):
            raise ValueError("Volume is outside this pool's storage-curve range.")
        return float(np.interp(volume_m3, self.volume_m3, self.level_m))


@dataclass(frozen=True)
class CapacityGraph:
    """Node IDs are 1-based; leaves retain watershed IDs, 0 is an exterior sink."""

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

    def storage_curve(self, node_id: int) -> StorageCurve:
        self.node(node_id)
        start, stop = self.curve_offsets[node_id - 1:node_id + 1]
        return StorageCurve(self.curve_volume_m3[start:stop], self.curve_level_m[start:stop])


def _compress_curve(
    volume: NDArray[np.float64], level: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    # Exact inverse curves are linear between these knots, so their maximum
    # deviation from a compressed segment occurs at an original knot.
    keep = np.zeros(level.size, dtype=bool)
    keep[[0, -1]] = True
    pending = [(0, level.size - 1)]
    while pending:
        first, last = pending.pop()
        if last - first < 2:
            continue
        predicted = level[first] + (
            (volume[first + 1:last] - volume[first])
            / (volume[last] - volume[first]) * (level[last] - level[first])
        )
        errors = np.abs(predicted - level[first + 1:last])
        worst = int(np.argmax(errors))
        if errors[worst] > 0.01 * (1 - 1e-10):
            middle = first + 1 + worst
            keep[middle] = True
            pending.extend(((first, middle), (middle, last)))
    compressed_volume, compressed_level = volume[keep], level[keep]
    error = float(np.max(np.abs(np.interp(volume, compressed_volume, compressed_level) - level)))
    if error > 0.01:
        raise RuntimeError("Storage-curve interpolation exceeded the 1 cm error bound.")
    return compressed_volume, compressed_level, error


def _boundary_connections(
    elevation: NDArray[np.float64], labels: NDArray[np.uint16] | NDArray[np.uint32],
) -> tuple[SpillConnection, ...]:
    height, width = elevation.shape
    indices = np.arange(elevation.size, dtype=np.int64).reshape(elevation.shape)
    candidates = []

    def reduce_edges(a, b, saddle, source, target):
        order = np.lexsort((target, source, saddle, b, a))
        a, b = a[order], b[order]
        first = np.concatenate(([True], (a[1:] != a[:-1]) | (b[1:] != b[:-1])))
        chosen = order[first]
        return a[first], b[first], saddle[chosen], source[chosen], target[chosen]

    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        source = (slice(0, height - dy), slice(max(0, -dx), min(width, width - dx)))
        target = (slice(dy, height), slice(max(0, dx), min(width, width + dx)))
        different = (
            np.isfinite(elevation[source]) & np.isfinite(elevation[target])
            & (labels[source] != labels[target])
        )
        a, b = labels[source][different], labels[target][different]
        if not a.size:
            continue
        source_pixels, target_pixels = indices[source][different], indices[target][different]
        saddle = np.maximum(elevation[source][different], elevation[target][different])
        reverse = a > b
        candidates.append(reduce_edges(
            np.minimum(a, b), np.maximum(a, b), saddle,
            np.where(reverse, target_pixels, source_pixels),
            np.where(reverse, source_pixels, target_pixels),
        ))
    if not candidates:
        return ()
    a, b, saddle, source, target = reduce_edges(*(
        np.concatenate([candidate[index] for candidate in candidates]) for index in range(5)
    ))
    order = np.lexsort((b, a, saddle))
    return tuple(
        SpillConnection(
            int(a[index]), int(b[index]), float(saddle[index]),
            divmod(int(source[index]), width), divmod(int(target[index]), width),
        )
        for index in order
    )


def build_capacity_graph(
    elevation: NDArray[np.float64],
    leaf_labels: NDArray[np.uint16] | NDArray[np.uint32],
    *,
    pixel_area_m2: float,
) -> CapacityGraph:
    """Build over retained catchments, ignoring their sub-threshold pockets.

    Geometry within each retained catchment is treated as one simple pool.
    Exact saddle events remain unrounded. Equal-height multiway connections
    become deterministic binary nodes with zero operating-level range.
    Exterior-connected components never become storage parents.
    """
    leaf_count = int(leaf_labels.max())
    connections = _boundary_connections(elevation, leaf_labels)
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
        raise RuntimeError("A capacity-graph component has no exterior outlet.")

    positive = leaf_labels.ravel() > 0
    labels = leaf_labels.ravel()[positive]
    heights = elevation.ravel()[positive]
    order = np.lexsort((heights, labels))
    heights = heights[order]
    counts = np.bincount(labels.astype(np.int64), minlength=leaf_count + 1)
    offsets = np.cumsum(counts)
    distributions: dict[int, tuple[NDArray[np.float64], NDArray[np.int64]]] = {}
    for leaf in range(1, leaf_count + 1):
        levels, frequencies = np.unique(heights[offsets[leaf - 1]:offsets[leaf]], return_counts=True)
        distributions[leaf] = (levels, frequencies)
        minimum_levels[leaf - 1] = float(levels[0])

    nodes = []
    curve_volumes, curve_levels = [], []
    curve_offsets = [0]
    for index, pair in enumerate(children):
        node_id = index + 1
        baseline = 0.0
        if pair is not None:
            left_z, left_count = distributions.pop(pair[0])
            right_z, right_count = distributions.pop(pair[1])
            levels = np.union1d(left_z, right_z)
            frequencies = np.zeros(levels.size, dtype=np.int64)
            frequencies[np.searchsorted(levels, left_z)] += left_count
            frequencies[np.searchsorted(levels, right_z)] += right_count
            distributions[node_id] = (levels, frequencies)
            baseline = nodes[pair[0] - 1].capacity_m3 + nodes[pair[1] - 1].capacity_m3
        levels, frequencies = distributions[node_id]
        low, high = minimum_levels[index], spill_levels[index]
        if not np.isfinite(high) or high < low:
            raise RuntimeError("Invalid capacity-node operating range.")
        knots = np.unique(np.concatenate(([low], levels[(levels > low) & (levels < high)], [high])))
        count_sum = np.concatenate(([0], np.cumsum(frequencies)))
        reference = float(levels[0])
        elevation_sum = np.concatenate(([0.0], np.cumsum((levels - reference) * frequencies)))
        wet = np.searchsorted(levels, knots, side="left")
        volume = ((knots - reference) * count_sum[wet] - elevation_sum[wet]) * pixel_area_m2
        volume += baseline - volume[0]
        if not np.isfinite(volume).all() or np.any(np.diff(volume) <= 0):
            raise RuntimeError("Invalid storage curve: volumes must be finite and strictly increasing.")
        compressed_v, compressed_h, error = _compress_curve(volume, knots)
        curve_volumes.append(compressed_v)
        curve_levels.append(compressed_h)
        curve_offsets.append(curve_offsets[-1] + compressed_v.size)
        nodes.append(CapacityNode(
            node_id, parents[index], pair, low, high, baseline, float(volume[-1]),
            spill_edges[index], spill_sources[index], spill_targets[index], error,
        ))
        if parents[index] == 0:
            distributions.pop(node_id)
    with np.errstate(over="raise"):
        ground = elevation.astype(np.float32, copy=True)
    return CapacityGraph(
        tuple(nodes), connections, leaf_count, np.array(curve_offsets, dtype=np.int64),
        np.concatenate(curve_volumes) if curve_volumes else np.array([], dtype=np.float64),
        np.concatenate(curve_levels) if curve_levels else np.array([], dtype=np.float64),
        leaf_labels, ground,
    )
