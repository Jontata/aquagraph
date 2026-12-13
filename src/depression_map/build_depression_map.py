"""Build in-memory volume-qualified depressions and contributing catchments."""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .capacity_graph import CapacityGraph, SurfaceAreas, build_capacity_graph


@dataclass(frozen=True)
class Watershed:
    """One retained group; all pixel coordinates are zero-based (row, column).

    The spillover point is the last pixel inside this catchment; its target
    lies in downstream_watershed_id (0 denotes exterior-draining terrain).
    """

    watershed_id: int
    depression_area_m2: float
    catchment_area_m2: float
    storage_volume_m3: float
    spill_elevation_m: float
    floor_elevation_m: float
    bottom_point: tuple[int, int]
    spillover_point: tuple[int, int]
    spillover_target: tuple[int, int]
    downstream_watershed_id: int
    surface_areas: SurfaceAreas | None = None


@dataclass(frozen=True)
class DepressionMap:
    """Shared spatial grids and watershed records, all held in memory.

    Positive labels match watershed_id; 0 means no retained group.
    valid_mask distinguishes NoData from valid cells draining outside.
    Watershed records are ordered by ID; record index equals watershed_id - 1.
    """

    catchment_labels: NDArray[np.uint16] | NDArray[np.uint32]
    depression_labels: NDArray[np.uint16] | NDArray[np.uint32]
    depth_at_spill_m: NDArray[np.float32]
    valid_mask: NDArray[np.bool_]
    watersheds: tuple[Watershed, ...]
    pixel_area_m2: float
    minimum_volume_m3: float
    capacity_graph: CapacityGraph


def build_depression_map(
    elevation: ArrayLike, *, minimum_volume_m3: float, pixel_area_m2: float,
    open_boundary_mask: NDArray[np.bool_] | None = None,
) -> DepressionMap:
    """Analyze a 2-D elevation array in metres without file I/O or input mutation.

    Supply the area of one uniform grid cell in square metres. Masked and
    nonfinite cells are barriers; the outer rectangle is an open outlet.
    open_boundary_mask optionally marks additional valid outlet cells along
    a polygon boundary; it must be a boolean grid matching elevation.
    Retain groups whose filling-to-spill storage meets minimum_volume_m3.
    Spatial areas are represented by shared label grids, not a full mask per
    watershed. A tied spill has one deterministic representative edge.
    This is static storage/catchment preprocessing, not a rainfall simulation.
    """
    hierarchy = build_depression_hierarchy(elevation, open_boundary_mask=open_boundary_mask)
    mapping = map_volume_depressions(
        hierarchy, minimum_volume_m3=minimum_volume_m3, pixel_area_m2=pixel_area_m2,
    )
    spill_edges = find_spill_edges(hierarchy, mapping)
    group_count = mapping.sink_indices.size
    depression_counts = np.bincount(mapping.depression_labels.ravel(), minlength=group_count)
    catchment_counts = np.bincount(mapping.catchment_labels.ravel(), minlength=group_count)
    width = hierarchy.elevation.shape[1]
    catchments = mapping.catchment_labels.ravel()
    watersheds = []
    for group in range(1, group_count):
        source, target = (int(index) for index in spill_edges[group])
        watersheds.append(Watershed(
            watershed_id=group,
            depression_area_m2=float(depression_counts[group] * pixel_area_m2),
            catchment_area_m2=float(catchment_counts[group] * pixel_area_m2),
            storage_volume_m3=float(mapping.storage_volume_m3[group]),
            spill_elevation_m=float(mapping.spill_elevation_m[group]),
            floor_elevation_m=float(mapping.floor_elevation_m[group]),
            bottom_point=divmod(int(mapping.sink_indices[group]), width),
            spillover_point=divmod(source, width),
            spillover_target=divmod(target, width),
            downstream_watershed_id=int(catchments[target]),
        ))
    with np.errstate(over="raise"):
        stored_depth = mapping.depth_at_spill_m.astype(np.float32)
    catchment_labels = _compact_labels(mapping.catchment_labels)
    capacity_graph = build_capacity_graph(
        hierarchy.elevation, catchment_labels, pixel_area_m2=pixel_area_m2,
    )
    return DepressionMap(
        catchment_labels=catchment_labels,
        depression_labels=_compact_labels(mapping.depression_labels),
        depth_at_spill_m=stored_depth,
        valid_mask=np.isfinite(hierarchy.elevation),
        watersheds=tuple(watersheds),
        pixel_area_m2=pixel_area_m2,
        minimum_volume_m3=minimum_volume_m3,
        capacity_graph=capacity_graph,
    )


def _compact_labels(labels: NDArray[np.int64]) -> NDArray[np.uint16] | NDArray[np.uint32]:
    maximum_id = int(labels.max())
    if maximum_id > np.iinfo(np.uint32).max or labels.min() < 0:
        raise ValueError("Watershed labels must fit in uint32.")
    if maximum_id <= np.iinfo(np.uint16).max:
        return labels.astype(np.uint16)
    return labels.astype(np.uint32)


@dataclass(frozen=True)
class _DrainageMapping:
    """C-order indices; -1 means NoData/outside, label 0 means NoData/outlet."""

    flow_to: NDArray[np.int64]
    sink_indices: NDArray[np.int64]
    labels: NDArray[np.int64]


def _map_downhill(
    elevation: ArrayLike, open_boundary_mask: NDArray[np.bool_] | None = None,
) -> _DrainageMapping:
    """Route original-height plateaus downhill with an open outer boundary."""
    heights = np.ma.asarray(elevation, dtype=np.float64).filled(np.nan)
    if heights.ndim != 2 or heights.size == 0:
        raise ValueError("Elevation must be a nonempty two-dimensional array.")
    valid = np.isfinite(heights)
    if not valid.any():
        raise ValueError("Elevation contains no valid pixels.")
    if open_boundary_mask is not None and (
        open_boundary_mask.shape != heights.shape or open_boundary_mask.dtype != np.bool_
    ):
        raise ValueError("open_boundary_mask must be a boolean grid matching elevation.")
    height, width = heights.shape
    indices = np.arange(heights.size, dtype=np.int64).reshape(heights.shape)
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    flow_to = np.full(heights.shape, -1, dtype=np.int64)
    flat_flow = flow_to.ravel()
    flat_heights = heights.ravel()
    flat_valid = valid.ravel()
    visited = np.zeros(heights.size, dtype=bool)

    def neighbors(index: int) -> Iterator[int]:
        row, col = divmod(index, width)
        for dy, dx in offsets:
            if 0 <= row + dy < height and 0 <= col + dx < width:
                yield (row + dy) * width + col + dx

    for start in np.flatnonzero(flat_valid):
        if visited[start]:
            continue
        sink = int(start)
        level = flat_heights[start]
        exit_edge: tuple[float, int, int] | None = None
        queue = deque([int(start)])
        visited[start] = True
        while queue:
            current = queue.popleft()
            row, col = divmod(current, width)
            if (
                row in (0, height - 1) or col in (0, width - 1)
                or (open_boundary_mask is not None and open_boundary_mask[row, col])
            ):
                candidate = (-np.inf, heights.size, current)
                if exit_edge is None or candidate < exit_edge:
                    exit_edge = candidate
            if (flat_heights[current], current) < (flat_heights[sink], sink):
                sink = current
            for neighbor in neighbors(current):
                if not flat_valid[neighbor]:
                    continue
                if flat_heights[neighbor] < level:
                    candidate = (float(flat_heights[neighbor]), neighbor, current)
                    if exit_edge is None or candidate < exit_edge:
                        exit_edge = candidate
                elif flat_heights[neighbor] == level and not visited[neighbor]:
                    visited[neighbor] = True
                    queue.append(neighbor)

        if exit_edge is None:
            root = sink
            flat_flow[root] = root
        else:
            _, destination, root = exit_edge
            flat_flow[root] = destination
        queue = deque([root])
        while queue:
            current = queue.popleft()
            for neighbor in neighbors(current):
                if flat_valid[neighbor] and flat_flow[neighbor] < 0 and flat_heights[neighbor] == level:
                    flat_flow[neighbor] = current
                    queue.append(neighbor)

    sinks = np.append(np.where(valid, flow_to, indices).ravel(), heights.size)
    while True:
        downstream = sinks[sinks]
        if np.array_equal(downstream, sinks):
            break
        sinks = downstream
    roots = sinks[:-1].reshape(heights.shape)
    sink_indices = np.where(valid & (roots < heights.size), roots, -1)
    flow_to[flow_to == heights.size] = -1
    labels = np.zeros(heights.shape, dtype=np.int64)
    retained = valid & (sink_indices >= 0)
    _, inverse = np.unique(sink_indices[retained], return_inverse=True)
    labels[retained] = inverse + 1
    return _DrainageMapping(flow_to, sink_indices, labels)


@dataclass(frozen=True)
class DepressionHierarchy:
    """Unrounded watershed/spill graph and its ascending-flood binary merge tree.

    Basin/leaf 0 is the outside outlet at -infinity. Internal tree nodes start
    after the leaves. Same-height merges are simultaneous flood events represented
    in deterministic binary order, not additional retained depressions.
    """

    elevation: NDArray[np.float64]
    basin_labels: NDArray[np.int64]
    basin_sinks: NDArray[np.int64]
    basin_floor_m: NDArray[np.float64]
    edge_basins: NDArray[np.int64]
    edge_spill_m: NDArray[np.float64]
    node_children: NDArray[np.int64]
    node_parent: NDArray[np.int64]
    node_merge_m: NDArray[np.float64]
    node_spill_m: NDArray[np.float64]
    node_floor_m: NDArray[np.float64]


@dataclass(frozen=True)
class VolumeDepressionMapping:
    """Volume-qualified depression/catchment IDs; 0 means no retained group.

    Spill/floor/sink/storage vectors are indexed by group ID; 0 is unused.
    Depths describe separate filling-to-spill states, not one rainfall event.
    """

    catchment_labels: NDArray[np.int64]
    depression_labels: NDArray[np.int64]
    depth_at_spill_m: NDArray[np.float64]
    spill_elevation_m: NDArray[np.float64]
    floor_elevation_m: NDArray[np.float64]
    sink_indices: NDArray[np.int64]
    storage_volume_m3: NDArray[np.float64]


def _find_root(parent: NDArray[np.int64], index: int) -> int:
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = int(parent[index])
    return index


def build_depression_hierarchy(
    elevation: ArrayLike, *, open_boundary_mask: NDArray[np.bool_] | None = None,
) -> DepressionHierarchy:
    """Flood unrounded basins through ascending saddles with an open outer edge.

    The minimum saddle graph of downhill catchments preserves the raster's
    sublevel-set connectivity, allowing union-find flooding at basin rather than
    individual-pixel scale. NoData is a barrier, not an invented elevation.
    """
    heights = np.ma.asarray(elevation, dtype=np.float64).filled(np.nan)
    base = _map_downhill(heights, open_boundary_mask)
    valid = np.isfinite(heights)
    labels = base.labels
    sinks = np.concatenate((
        np.array([-1], dtype=np.int64),
        np.unique(base.sink_indices[labels > 0]),
    ))
    floors = np.full(sinks.size, -np.inf, dtype=np.float64)
    floors[1:] = heights.ravel()[sinks[1:]]
    height, width = heights.shape
    pairs = []
    saddles = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        source = (slice(0, height - dy), slice(max(0, -dx), min(width, width - dx)))
        target = (slice(dy, height), slice(max(0, dx), min(width, width + dx)))
        different = valid[source] & valid[target] & (labels[source] != labels[target])
        a, b = labels[source][different], labels[target][different]
        pairs.append(np.column_stack((np.minimum(a, b), np.maximum(a, b))))
        saddles.append(np.maximum(heights[source][different], heights[target][different]))
    edge_basins = np.concatenate(pairs)
    edge_spill = np.concatenate(saddles)
    if edge_spill.size:
        keys = edge_basins[:, 0] * sinks.size + edge_basins[:, 1]
        order = np.lexsort((edge_spill, keys))
        ordered_keys = keys[order]
        first = np.concatenate(([True], ordered_keys[1:] != ordered_keys[:-1]))
        order = order[first]
        edge_basins, edge_spill = edge_basins[order], edge_spill[order]
        order = np.argsort(edge_spill, kind="stable")
        edge_basins, edge_spill = edge_basins[order], edge_spill[order]

    size = 2 * sinks.size - 1
    children = np.full((size, 2), -1, dtype=np.int64)
    node_parent = np.full(size, -1, dtype=np.int64)
    merge_m = np.full(size, np.nan, dtype=np.float64)
    spill_m = np.full(size, np.nan, dtype=np.float64)
    node_floor = np.full(size, np.nan, dtype=np.float64)
    merge_m[:sinks.size] = floors
    node_floor[:sinks.size] = floors
    parent = np.arange(sinks.size, dtype=np.int64)
    current_node = parent.copy()
    next_node = sinks.size
    for (a, b), saddle in zip(edge_basins, edge_spill):
        ra, rb = _find_root(parent, int(a)), _find_root(parent, int(b))
        if ra == rb:
            continue
        left, right = sorted((int(current_node[ra]), int(current_node[rb])))
        children[next_node] = (left, right)
        node_parent[[left, right]] = next_node
        spill_m[[left, right]] = saddle
        merge_m[next_node] = saddle
        node_floor[next_node] = min(node_floor[left], node_floor[right])
        parent[rb] = ra
        current_node[ra] = next_node
        next_node += 1
    outside_root = _find_root(parent, 0)
    if any(_find_root(parent, i) != outside_root for i in range(sinks.size)):
        raise ValueError("A valid elevation component has no path to the open outer boundary.")
    return DepressionHierarchy(
        heights, labels, sinks, floors, edge_basins, edge_spill,
        children[:next_node], node_parent[:next_node], merge_m[:next_node],
        spill_m[:next_node], node_floor[:next_node],
    )


def map_volume_depressions(
    hierarchy: DepressionHierarchy, *, minimum_volume_m3: float, pixel_area_m2: float,
) -> VolumeDepressionMapping:
    """Retain basins storing at least x m3 at their first remaining spill.

    Activate pixels below each ascending saddle, maintaining submerged cell
    counts and elevation sums per union-find component. A small-volume basin
    joins a qualified neighbor; if both are small, retain their deepest bottom.
    Never replace a qualified bottom with a deeper but disconnected small pit.
    """
    if not np.isfinite(minimum_volume_m3) or minimum_volume_m3 <= 0:
        raise ValueError("minimum_volume_m3 must be finite and positive.")
    if not np.isfinite(pixel_area_m2) or pixel_area_m2 <= 0:
        raise ValueError("pixel_area_m2 must be finite and positive.")
    parent = np.arange(hierarchy.basin_sinks.size, dtype=np.int64)
    wet_count = np.zeros(parent.size, dtype=np.int64)
    elevation_sum = np.zeros(parent.size, dtype=np.float64)
    heights = hierarchy.elevation.ravel()
    basins = hierarchy.basin_labels.ravel()
    order = np.flatnonzero(basins > 0)
    order = order[np.argsort(heights[order], kind="stable")]
    reference = float(np.min(heights[np.isfinite(heights)]))
    position = 0
    for (a, b), saddle in zip(hierarchy.edge_basins, hierarchy.edge_spill_m):
        while position < order.size and heights[order[position]] < saddle:
            index = int(order[position])
            root = _find_root(parent, int(basins[index]))
            if root != 0:
                wet_count[root] += 1
                elevation_sum[root] += heights[index] - reference
            position += 1
        ra, rb = _find_root(parent, int(a)), _find_root(parent, int(b))
        if ra == rb:
            continue
        volume_a = (
            np.inf if ra == 0 else
            ((saddle - reference) * wet_count[ra] - elevation_sum[ra]) * pixel_area_m2
        )
        volume_b = (
            np.inf if rb == 0 else
            ((saddle - reference) * wet_count[rb] - elevation_sum[rb]) * pixel_area_m2
        )
        qualifies_a = volume_a >= minimum_volume_m3
        qualifies_b = volume_b >= minimum_volume_m3
        if qualifies_a and qualifies_b:
            continue
        if qualifies_a:
            survivor, absorbed = ra, rb
        elif qualifies_b:
            survivor, absorbed = rb, ra
        elif (hierarchy.basin_floor_m[ra], ra) <= (hierarchy.basin_floor_m[rb], rb):
            survivor, absorbed = ra, rb
        else:
            survivor, absorbed = rb, ra
        parent[absorbed] = survivor
        wet_count[survivor] += wet_count[absorbed]
        elevation_sum[survivor] += elevation_sum[absorbed]

    result = _map_basin_groups(hierarchy, parent, pixel_area_m2=pixel_area_m2)
    if not np.all(result.storage_volume_m3[1:] >= minimum_volume_m3):
        raise RuntimeError("Retained basin does not meet the minimum volume at its spill.")
    return result


def _map_basin_groups(
    hierarchy: DepressionHierarchy, parent: NDArray[np.int64], *,
    pixel_area_m2: float,
) -> VolumeDepressionMapping:
    floors = hierarchy.basin_floor_m
    roots = np.array([_find_root(parent, i) for i in range(parent.size)], dtype=np.int64)
    retained = np.unique(roots[roots != 0])
    retained = retained[np.argsort(hierarchy.basin_sinks[retained])]
    root_to_group = np.zeros(parent.size, dtype=np.int64)
    root_to_group[retained] = np.arange(1, retained.size + 1)
    leaf_to_group = root_to_group[roots]
    catchments = leaf_to_group[hierarchy.basin_labels]
    spill = np.full(retained.size + 1, np.inf, dtype=np.float64)
    group_edges = leaf_to_group[hierarchy.edge_basins]
    boundary = group_edges[:, 0] != group_edges[:, 1]
    for side in (0, 1):
        np.minimum.at(spill, group_edges[boundary, side], hierarchy.edge_spill_m[boundary])
    spill[0] = np.nan
    group_sinks = np.concatenate((np.array([-1], dtype=np.int64), hierarchy.basin_sinks[retained]))
    group_floors = np.concatenate((np.array([np.nan]), floors[retained]))
    heights = hierarchy.elevation
    height, width = heights.shape
    depressions = np.zeros(heights.shape, dtype=np.int64)
    flat_labels = depressions.ravel()
    visited = np.zeros(heights.size, dtype=bool)
    flat_catchments = catchments.ravel()
    flat_heights = heights.ravel()
    for group, sink in enumerate(group_sinks[1:], start=1):
        queue = deque([int(sink)])
        flat_labels[sink] = group
        visited[sink] = True
        while queue:
            current = queue.popleft()
            row, col = divmod(current, width)
            for rr in range(max(0, row - 1), min(height, row + 2)):
                for cc in range(max(0, col - 1), min(width, col + 2)):
                    neighbor = rr * width + cc
                    if (
                        not visited[neighbor]
                        and flat_catchments[neighbor] == group
                        and flat_heights[neighbor] <= spill[group]
                    ):
                        visited[neighbor] = True
                        if flat_heights[neighbor] < spill[group]:
                            flat_labels[neighbor] = group
                        queue.append(neighbor)
    depth = np.zeros(heights.shape, dtype=np.float64)
    wet = depressions > 0
    depth[wet] = spill[depressions[wet]] - heights[wet]
    depth[~np.isfinite(heights)] = np.nan
    storage = np.bincount(
        depressions[wet], weights=depth[wet] * pixel_area_m2,
        minlength=group_sinks.size,
    ).astype(np.float64, copy=False)
    storage[0] = np.nan
    return VolumeDepressionMapping(
        catchments, depressions, depth, spill, group_floors, group_sinks, storage,
    )


def find_spill_edges(
    hierarchy: DepressionHierarchy, mapping: VolumeDepressionMapping,
) -> NDArray[np.int64]:
    """Return (last inside pixel, first outside pixel), indexed by group ID.

    Follow the retained bottom's connected pool through cells at or below its
    spill level, including dry saddle cells. Choose the lexicographically first
    source/target pair when multiple boundary edges spill at the same level.
    Index 0 is unused; pixel indices are flattened in C order.
    """
    heights = hierarchy.elevation.ravel()
    catchments = mapping.catchment_labels.ravel()
    height, width = hierarchy.elevation.shape
    edges = np.full((mapping.sink_indices.size, 2), -1, dtype=np.int64)
    visited = np.zeros(heights.size, dtype=bool)
    for group, sink in enumerate(mapping.sink_indices[1:], start=1):
        level = mapping.spill_elevation_m[group]
        queue = deque([int(sink)])
        visited[sink] = True
        best: tuple[int, int] | None = None
        while queue:
            current = queue.popleft()
            row, col = divmod(current, width)
            for rr in range(max(0, row - 1), min(height, row + 2)):
                for cc in range(max(0, col - 1), min(width, col + 2)):
                    neighbor = rr * width + cc
                    if not np.isfinite(heights[neighbor]) or heights[neighbor] > level:
                        continue
                    if catchments[neighbor] != group:
                        if max(heights[current], heights[neighbor]) == level:
                            candidate = (current, neighbor)
                            if best is None or candidate < best:
                                best = candidate
                    elif not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
        if best is None:
            raise RuntimeError(f"No reachable spill edge for retained group {group}.")
        edges[group] = best
    return edges

