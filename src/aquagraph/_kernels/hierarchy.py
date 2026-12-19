"""Merge tree, volume filter, spill-level cells and spill edges of the basin graph on flat C-order grids.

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
def basin_sinks(cell_sinks, labels, basin_count):
    """Sink cell of each basin; the outside gets NO_CELL."""
    sinks = np.full(basin_count, NO_CELL, labels.dtype)
    for cell in range(cell_sinks.size):
        if cell_sinks[cell] == cell:
            sinks[labels[cell]] = cell
    return sinks


@kernel
def _find_root(parent, index):
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


@kernel
def build_merge_tree(edge_basins, edge_spill, children, node_parent, merge_m, spill_m, node_sink):
    """Join basins through the ordered edges into a binary merge tree; returns the merge count.

    Leaves must already carry their merge_m and node_sink. A joining edge adds a node whose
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
        node_sink[next_node] = min(node_sink[left], node_sink[right])
        parent[rb] = ra
        current_node[ra] = next_node
        next_node += 1
    return next_node - basin_count


@kernel
def filter_by_volume(
    heights, labels, node_parent, node_merge_m, edge_basins, edge_spill, sinks_m,
    minimum_volume_m3, pixel_area_m2, edge_cells, spill_cells,
):
    """Union-find parents of the basins after the volume filter of map_volume_depressions.

    Unless spill_cells is empty, spill_cells[root] becomes, for each component root absorbed into another,
    the cell across the absorbing edge (from edge_cells, the edges' low and high cells).
    """
    basin_count = sinks_m.size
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
        survivor, absorbed = _survivor(ra, rb, qualified, sinks_m)
        parent[absorbed] = survivor
        if spill_cells.size:
            spill_cells[absorbed] = edge_cells[edge, 1] if absorbed == ra else edge_cells[edge, 0]
        if not qualified[survivor]:
            wet_count[survivor] += wet_count[absorbed]
            elevation_sum[survivor] += elevation_sum[absorbed]
    return parent


@kernel
def _survivor(ra, rb, qualified, sinks_m):
    """(survivor, absorbed): the qualified root, else the lower (sink, root)."""
    if qualified[ra]:
        return ra, rb
    if qualified[rb]:
        return rb, ra
    if (sinks_m[ra], ra) <= (sinks_m[rb], rb):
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
def assign_basins(parent, basin_sinks, sinks_m):
    """Retained depression of each basin, and each depression's sink cell and elevation (NO_CELL and NaN for 0).

    Retained depressions are the final roots other than the outside, numbered from 1 in label (= sink) order.
    """
    root_depression = np.zeros(parent.size, basin_sinks.dtype)
    depression_count = 1
    for basin in range(1, parent.size):
        if parent[basin] == basin:
            root_depression[basin] = depression_count
            depression_count += 1
    depression_sinks = np.full(depression_count, NO_CELL, basin_sinks.dtype)
    depression_sink_m = np.full(depression_count, np.nan)
    basin_depression = np.empty(parent.size, basin_sinks.dtype)
    for basin in range(parent.size):
        depression = basin_depression[basin] = root_depression[_find_root(parent, basin)]
        if parent[basin] == basin and basin != OUTSIDE_LABEL:
            depression_sinks[depression] = basin_sinks[basin]
            depression_sink_m[depression] = sinks_m[basin]
    return basin_depression, depression_sinks, depression_sink_m


@parallel_kernel
def label_catchments(basin_labels, basin_depression, labels):
    """labels[cell] = basin_depression[basin_labels[cell]]; labels has a dtype holding every catchment."""
    for cell in prange(basin_labels.size):
        labels[cell] = basin_depression[basin_labels[cell]]


@kernel
def depression_spill_levels(edge_basins, edge_spill, basin_depression, depression_count):
    """Lowest spill into another catchment per retained depression: inf without one, NaN for 0."""
    spill = np.full(depression_count, np.inf)
    for edge in range(edge_spill.size):
        depression_a, depression_b = basin_depression[edge_basins[edge, 0]], basin_depression[edge_basins[edge, 1]]
        if depression_a != depression_b:
            spill[depression_a] = min(spill[depression_a], edge_spill[edge])
            spill[depression_b] = min(spill[depression_b], edge_spill[edge])
    spill[OUTSIDE_LABEL] = np.nan
    return spill


@kernel
def map_spill_level_cells(heights, width, catchments, depression_sinks, levels):
    """Each depression's sink plus the 8-connected cells of its catchment at or below its spill level.

    Returns (offsets, cells): depression d owns cells[offsets[d]:offsets[d + 1]].
    """
    height = heights.size // width
    depression_count = depression_sinks.size
    capacity = depression_count
    for cell in range(catchments.size):
        if catchments[cell] != OUTSIDE_LABEL and heights[cell] <= levels[catchments[cell]]:
            capacity += 1
    cells = np.empty(capacity, depression_sinks.dtype)
    offsets = np.zeros(depression_count + 1, np.int64)
    visited = np.zeros(heights.size, np.bool_)
    tail = 0
    for depression in range(1, depression_count):
        head = tail
        cells[tail] = depression_sinks[depression]
        visited[depression_sinks[depression]] = True
        tail += 1
        while head < tail:
            current = cells[head]
            head += 1
            for step in range(NEIGHBOR_COUNT):
                other = neighbor(current // width, current % width, step, height, width)
                if (
                    other != OFF_GRID and not visited[other]
                    and catchments[other] == depression and heights[other] <= levels[depression]
                ):
                    visited[other] = True
                    cells[tail] = other
                    tail += 1
        offsets[depression + 1] = tail
    return offsets, cells[:tail]


@kernel
def label_depressions(heights, catchments, spill_level_offsets, spill_level_cells, depression_sinks, levels):
    """Depression labels: each depression's sink and its spill-level cells below the level."""
    depressions = np.zeros(heights.size, catchments.dtype)
    for depression in range(1, depression_sinks.size):
        for cell in spill_level_cells[spill_level_offsets[depression]:spill_level_offsets[depression + 1]]:
            if heights[cell] < levels[depression] or cell == depression_sinks[depression]:
                depressions[cell] = depression
    return depressions


@kernel
def depression_capacity(heights, depressions, levels, pixel_area_m2):
    """Capacity per retained depression: float64 (level - height) * pixel_area_m2 summed in C order; NaN for 0."""
    capacity = np.zeros(levels.size)
    for cell in range(heights.size):
        depression = depressions[cell]
        if depression != OUTSIDE_LABEL and np.isfinite(heights[cell]):
            capacity[depression] += (levels[depression] - np.float64(heights[cell])) * pixel_area_m2
    capacity[OUTSIDE_LABEL] = np.nan
    return capacity


@kernel
def first_spill_edges(heights, width, catchments, spill_level_offsets, spill_level_cells, levels, edges):
    """Fill edges[d] with the smallest (spill-level cell, neighbour) spilling at the level of depression d.

    A neighbour spills if it is valid, in another catchment and max(both heights) equals the level.
    Returns the first depression without such an edge, or 0.
    """
    height = heights.size // width
    for depression in range(1, spill_level_offsets.size - 1):
        best = (np.int64(NO_CELL), np.int64(NO_CELL))
        for cell in spill_level_cells[spill_level_offsets[depression]:spill_level_offsets[depression + 1]]:
            for step in range(NEIGHBOR_COUNT):
                other = neighbor(cell // width, cell % width, step, height, width)
                if (
                    other != OFF_GRID and catchments[other] != depression and np.isfinite(heights[other])
                    and max(heights[cell], heights[other]) == levels[depression]
                    and (best[0] == NO_CELL or (np.int64(cell), other) < best)
                ):
                    best = (np.int64(cell), other)
        if best[0] == NO_CELL:
            return depression
        edges[depression, 0], edges[depression, 1] = best
    return 0
