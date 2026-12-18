"""Merge tree, volume filter, pools and spill edges of the basin graph on flat C-order grids.

Basin label 0 is the outside; labels > 0 rank the sinks in cell order. Union-find parents point
at basins, tree parents at nodes.
"""

import numpy as np
from numba import prange

from . import kernel, parallel_kernel
from .grid import NEIGHBOR_COUNT, OFF_GRID, OUTSIDE_LABEL, neighbor
from .sort import stable_argsort

NO_CELL = -1
NO_NODE = -1
SORT_BANDS = 8
BAND_SAMPLE = 1024


@kernel
def basin_sinks(sink_indices, labels, basin_count):
    """Sink cell of each basin; the outside gets NO_CELL."""
    sinks = np.full(basin_count, NO_CELL, labels.dtype)
    for cell in range(sink_indices.size):
        if sink_indices[cell] == cell:
            sinks[labels[cell]] = cell
    return sinks


@kernel
def _find_root(parent, index):
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


@kernel
def build_merge_tree(edge_basins, edge_spill, children, node_parent, merge_m, spill_m, node_floor):
    """Join basins through the ordered edges into a binary merge tree; returns the merge count.

    Leaves must already carry their merge_m and node_floor. A joining edge adds a node whose
    children are the two components' current nodes, lower first.
    """
    basin_count = (merge_m.size + 1) // 2
    parent = np.arange(basin_count)
    current_node = np.arange(basin_count)
    next_node = basin_count
    for edge in range(edge_spill.size):
        if next_node == merge_m.size:
            break
        ra = _find_root(parent, edge_basins[edge, 0])
        rb = _find_root(parent, edge_basins[edge, 1])
        if ra == rb:
            continue
        left = min(current_node[ra], current_node[rb])
        right = max(current_node[ra], current_node[rb])
        children[next_node, 0], children[next_node, 1] = left, right
        node_parent[left] = node_parent[right] = next_node
        spill_m[left] = spill_m[right] = merge_m[next_node] = edge_spill[edge]
        node_floor[next_node] = min(node_floor[left], node_floor[right])
        parent[rb] = ra
        current_node[ra] = next_node
        next_node += 1
    return next_node - basin_count


@kernel
def filter_by_volume(
    heights, labels, node_parent, node_merge_m, edge_basins, edge_spill, floors,
    minimum_volume_m3, pixel_area_m2, edge_cells, spill_cells,
):
    """Union-find parents of the basins after the volume filter of map_volume_depressions.

    Unless spill_cells is empty, spill_cells[root] becomes, for each component root absorbed into another,
    the cell across the absorbing edge (from edge_cells, the edges' low and high cells).
    """
    basin_count = floors.size
    reference = _lowest_finite(heights)
    cells = _cells_below_outside(heights, labels, _outside_levels(node_parent, node_merge_m, basin_count))
    parent = np.arange(basin_count)
    qualified = np.zeros(basin_count, np.bool_)
    qualified[OUTSIDE_LABEL] = True
    wet_count = np.zeros(basin_count, np.int64)
    elevation_sum = np.zeros(basin_count, np.float64)
    position = 0
    for edge in range(edge_spill.size):
        saddle = edge_spill[edge]
        while position < cells.size and heights[cells[position]] < saddle:
            root = _find_root(parent, labels[cells[position]])
            if not qualified[root]:
                wet_count[root] += 1
                elevation_sum[root] += heights[cells[position]] - reference
            position += 1
        ra = _find_root(parent, edge_basins[edge, 0])
        rb = _find_root(parent, edge_basins[edge, 1])
        if ra == rb:
            continue
        for root in (ra, rb):
            if not qualified[root]:
                volume = ((saddle - reference) * wet_count[root] - elevation_sum[root]) * pixel_area_m2
                qualified[root] = volume >= minimum_volume_m3
        if qualified[ra] and qualified[rb]:
            continue
        survivor, absorbed = _survivor(ra, rb, qualified, floors)
        parent[absorbed] = survivor
        if spill_cells.size:
            spill_cells[absorbed] = edge_cells[edge, 1] if absorbed == ra else edge_cells[edge, 0]
        if not qualified[survivor]:
            wet_count[survivor] += wet_count[absorbed]
            elevation_sum[survivor] += elevation_sum[absorbed]
    return parent


@kernel
def _survivor(ra, rb, qualified, floors):
    """(survivor, absorbed): the qualified root, else the lower (floor, root)."""
    if qualified[ra]:
        return ra, rb
    if qualified[rb]:
        return rb, ra
    if (floors[ra], ra) <= (floors[rb], rb):
        return ra, rb
    return rb, ra


@kernel
def _lowest_finite(heights):
    lowest = np.inf
    for value in heights:
        if np.isfinite(value) and value < lowest:
            lowest = np.float64(value)
    return lowest


@kernel
def _outside_levels(node_parent, node_merge_m, basin_count):
    """Merge level of each basin's first ancestor on the outside's path to the root.

    Tree parents have higher node numbers than their children.
    """
    on_outside_path = np.zeros(node_parent.size, np.bool_)
    node = OUTSIDE_LABEL
    while node != NO_NODE:
        on_outside_path[node] = True
        node = node_parent[node]
    join_level = np.empty(node_parent.size, np.float64)
    for node in range(node_parent.size - 1, -1, -1):
        join_level[node] = node_merge_m[node] if on_outside_path[node] else join_level[node_parent[node]]
    return join_level[:basin_count]


@kernel
def _cells_below_outside(heights, labels, outside_level):
    """Basin cells below the level where their basin joins the outside, by height (ties in C order)."""
    count = 0
    for cell in range(labels.size):
        if labels[cell] != OUTSIDE_LABEL and heights[cell] < outside_level[labels[cell]]:
            count += 1
    cells = np.empty(count, labels.dtype)
    count = 0
    for cell in range(labels.size):
        if labels[cell] != OUTSIDE_LABEL and heights[cell] < outside_level[labels[cell]]:
            cells[count] = cell
            count += 1
    return _sorted_by_height(heights, cells)


@kernel
def _sorted_by_height(heights, cells):
    """cells[stable_argsort(heights[cells])], sorted one height band at a time to cut the sort's scratch space.

    The bands split at sampled heights, so equal heights share a band.
    """
    if cells.size < SORT_BANDS * BAND_SAMPLE:
        return cells[stable_argsort(heights[cells])]
    sample = np.sort(heights[cells[::cells.size // BAND_SAMPLE]])
    bounds = sample[np.arange(1, SORT_BANDS) * sample.size // SORT_BANDS]
    bands = np.empty(cells.size, np.uint8)
    for position in range(cells.size):
        bands[position] = np.searchsorted(bounds, heights[cells[position]], side="right")
    ordered = np.empty_like(cells)
    first = 0
    for band in range(SORT_BANDS):
        members = cells[bands == band]
        ordered[first:first + members.size] = members[stable_argsort(heights[members])]
        first += members.size
    return ordered


@kernel
def group_basins(parent, basin_sinks, floors):
    """Group of each basin, and each group's sink and floor (NO_CELL and NaN for group 0).

    Groups are the final roots other than the outside, numbered from 1 in label (= sink) order.
    """
    root_group = np.zeros(parent.size, basin_sinks.dtype)
    group_count = 1
    for basin in range(1, parent.size):
        if parent[basin] == basin:
            root_group[basin] = group_count
            group_count += 1
    group_sinks = np.full(group_count, NO_CELL, basin_sinks.dtype)
    group_floors = np.full(group_count, np.nan)
    basin_group = np.empty(parent.size, basin_sinks.dtype)
    for basin in range(parent.size):
        group = basin_group[basin] = root_group[_find_root(parent, basin)]
        if parent[basin] == basin and basin != OUTSIDE_LABEL:
            group_sinks[group] = basin_sinks[basin]
            group_floors[group] = floors[basin]
    return basin_group, group_sinks, group_floors


@parallel_kernel
def group_labels(basin_labels, basin_group, labels):
    """labels[cell] = basin_group[basin_labels[cell]]; labels has a dtype holding every group."""
    for cell in prange(basin_labels.size):
        labels[cell] = basin_group[basin_labels[cell]]


@kernel
def group_spill_levels(edge_basins, edge_spill, basin_group, group_count):
    """Lowest spill to another group per group: inf without one, NaN for group 0."""
    spill = np.full(group_count, np.inf)
    for edge in range(edge_spill.size):
        group_a, group_b = basin_group[edge_basins[edge, 0]], basin_group[edge_basins[edge, 1]]
        if group_a != group_b:
            spill[group_a] = min(spill[group_a], edge_spill[edge])
            spill[group_b] = min(spill[group_b], edge_spill[edge])
    spill[OUTSIDE_LABEL] = np.nan
    return spill


@kernel
def map_pools(heights, width, catchments, group_sinks, levels):
    """Each group's sink plus the 8-connected cells of its catchment at or below its level.

    Returns (offsets, cells): group g owns cells[offsets[g]:offsets[g + 1]].
    """
    height = heights.size // width
    group_count = group_sinks.size
    capacity = group_count
    for cell in range(catchments.size):
        if catchments[cell] != OUTSIDE_LABEL and heights[cell] <= levels[catchments[cell]]:
            capacity += 1
    cells = np.empty(capacity, group_sinks.dtype)
    offsets = np.zeros(group_count + 1, np.int64)
    visited = np.zeros(heights.size, np.bool_)
    tail = 0
    for group in range(1, group_count):
        head = tail
        cells[tail] = group_sinks[group]
        visited[group_sinks[group]] = True
        tail += 1
        while head < tail:
            current = cells[head]
            head += 1
            for step in range(NEIGHBOR_COUNT):
                other = neighbor(current // width, current % width, step, height, width)
                if (
                    other != OFF_GRID and not visited[other]
                    and catchments[other] == group and heights[other] <= levels[group]
                ):
                    visited[other] = True
                    cells[tail] = other
                    tail += 1
        offsets[group + 1] = tail
    return offsets, cells[:tail]


@kernel
def label_depressions(heights, catchments, pool_offsets, pool_cells, group_sinks, levels):
    """Depression labels: each group's sink and its pool cells below the level."""
    depressions = np.zeros(heights.size, catchments.dtype)
    for group in range(1, group_sinks.size):
        for cell in pool_cells[pool_offsets[group]:pool_offsets[group + 1]]:
            if heights[cell] < levels[group] or cell == group_sinks[group]:
                depressions[cell] = group
    return depressions


@kernel
def depression_storage(heights, depressions, levels, pixel_area_m2):
    """Storage per group: float64 (level - height) * pixel_area_m2 summed in C order; NaN for group 0."""
    storage = np.zeros(levels.size)
    for cell in range(heights.size):
        group = depressions[cell]
        if group != OUTSIDE_LABEL and np.isfinite(heights[cell]):
            storage[group] += (levels[group] - np.float64(heights[cell])) * pixel_area_m2
    storage[OUTSIDE_LABEL] = np.nan
    return storage


@kernel
def first_spill_edges(heights, width, catchments, pool_offsets, pool_cells, levels, edges):
    """Fill edges[g] with the smallest (pool cell, neighbour) spilling at the level of group g.

    A neighbour spills if it is valid, in another catchment and max(both heights) equals the level.
    Returns the first group without such an edge, or 0.
    """
    height = heights.size // width
    for group in range(1, pool_offsets.size - 1):
        best = (np.int64(NO_CELL), np.int64(NO_CELL))
        for cell in pool_cells[pool_offsets[group]:pool_offsets[group + 1]]:
            for step in range(NEIGHBOR_COUNT):
                other = neighbor(cell // width, cell % width, step, height, width)
                if (
                    other != OFF_GRID and catchments[other] != group and np.isfinite(heights[other])
                    and max(heights[cell], heights[other]) == levels[group]
                    and (best[0] == NO_CELL or (np.int64(cell), other) < best)
                ):
                    best = (np.int64(cell), other)
        if best[0] == NO_CELL:
            return group
        edges[group, 0], edges[group, 1] = best
    return 0
