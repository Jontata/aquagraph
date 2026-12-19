"""Where water goes from each cell: one-byte flow directions, and the spill of absorbed basins.

A cell's direction is its neighbour step (grid.neighbor), SINK for a basin's lowest cell or DRAINS_OUTSIDE. Water
reaching the sink of a basin that the volume filter absorbed spills over the saddle where it was absorbed, to the
cell across it (its spill cell); a retained depression's own basin has no spill cell, so paths end at its pond.
"""

import numpy as np
from numba import prange

from . import kernel, parallel_kernel
from .grid import neighbor

SINK = 8
DRAINS_OUTSIDE = 9
NO_CELL = -1
SITE_CELL = 1
SPILL_CELL = 2


@parallel_kernel
def flow_directions(flow_to, width, directions):
    """directions[cell]: the neighbour step of flow_to[cell], SINK where it is the cell, else DRAINS_OUTSIDE."""
    for cell in prange(flow_to.size):
        target = flow_to[cell]
        if target < 0:
            directions[cell] = DRAINS_OUTSIDE
        elif target == cell:
            directions[cell] = SINK
        else:
            code = (target // width - cell // width + 1) * 3 + (target % width - cell % width + 1)
            directions[cell] = code if code < 4 else code - 1


@kernel
def next_cell(cell, directions, width, basin_sinks, spill_cells):
    """The cell water moves to from `cell`, or NO_CELL at a retained depression's sink or outside."""
    direction = directions[cell]
    if direction < SINK:
        return neighbor(cell // width, cell % width, direction, directions.size // width, width)
    if direction == DRAINS_OUTSIDE:
        return NO_CELL
    return spill_cells[np.searchsorted(basin_sinks, cell)]


@kernel
def compile_sites(
    directions, width, basin_sinks, spill_cells, classes, class_of_code, site_cells, cell_elements,
    element_count, class_count, entry_cells,
):
    """Where each capture element's water comes from and goes.

    site_cells (ascending) are the cells of the elements, cell_elements[i] the element of site_cells[i]; a cell's
    class is class_of_code[classes[cell]]. An element's local cells are its own cells and those whose path reaches
    one of them before any other site cell. Its outlet is its cell with the most cells upstream, and its
    destination the element of the next site cell after the outlet (-1: the pond); upstream counts grow strictly
    along paths, so destinations never cycle. Returns (local counts, own counts) per element and class,
    destinations, and the first element on the path from each entry cell (-1 for none or a negative cell).
    """
    height = directions.size // width
    absorbed = np.flatnonzero(spill_cells >= 0)
    order = np.argsort(spill_cells[absorbed], kind="mergesort")
    jump_targets, jump_sources = spill_cells[absorbed[order]], basin_sinks[absorbed[order]]
    flags = np.zeros(directions.size, np.uint8)
    flags[site_cells] = SITE_CELL
    for cell in jump_targets:
        flags[cell] |= SPILL_CELL
    local = np.zeros((element_count, class_count), np.int64)
    own = np.zeros((element_count, class_count), np.int64)
    upstream = np.ones(site_cells.size, np.int64)
    site_parent = np.full(site_cells.size, -1, np.int64)
    stack = np.empty(64, np.int64)
    for index in range(site_cells.size):
        element, start = cell_elements[index], site_cells[index]
        surface_class = class_of_code[classes[start]]
        local[element, surface_class] += 1
        own[element, surface_class] += 1
        stack[0], top = start, 1
        while top > 0:
            top -= 1
            cell = stack[top]
            if cell != start:
                if flags[cell] & SITE_CELL:
                    site_parent[np.searchsorted(site_cells, cell)] = index
                    continue
                local[element, class_of_code[classes[cell]]] += 1
                upstream[index] += 1
            first = last = 0
            if flags[cell] & SPILL_CELL:
                first = np.searchsorted(jump_targets, cell)
                last = np.searchsorted(jump_targets, cell, side="right")
            if top + SINK + last - first > stack.size:
                stack = _grown(stack, top, top + SINK + last - first)
            row, col = cell // width, cell % width
            for step in range(SINK):
                other = neighbor(row, col, step, height, width)
                if other >= 0 and directions[other] == SINK - 1 - step:
                    stack[top] = other
                    top += 1
            for position in range(first, last):
                stack[top] = jump_sources[position]
                top += 1
    _accumulate(upstream, site_parent)
    destinations = _destinations(upstream, site_parent, cell_elements, element_count)
    entries = np.full(entry_cells.size, -1, np.int64)
    for index in range(entry_cells.size):
        cell = entry_cells[index]
        steps = 0
        while cell != NO_CELL and steps <= directions.size:
            if flags[cell] & SITE_CELL:
                entries[index] = cell_elements[np.searchsorted(site_cells, cell)]
                break
            cell = next_cell(cell, directions, width, basin_sinks, spill_cells)
            steps += 1
    return local, own, destinations, entries


@kernel
def _grown(stack, top, needed):
    """A copy of stack[:top] with room for at least `needed` entries."""
    grown = np.empty(max(2 * stack.size, needed), stack.dtype)
    grown[:top] = stack[:top]
    return grown


@kernel
def _accumulate(upstream, site_parent):
    """Add each site cell's upstream count to its next site cell downstream, children first."""
    pending = np.zeros(upstream.size, np.int64)
    for index in range(upstream.size):
        if site_parent[index] >= 0:
            pending[site_parent[index]] += 1
    ready = np.flatnonzero(pending == 0)
    queue = np.empty(upstream.size, np.int64)
    queue[:ready.size] = ready
    head, tail = 0, ready.size
    while head < tail:
        index = queue[head]
        head += 1
        parent = site_parent[index]
        if parent >= 0:
            upstream[parent] += upstream[index]
            pending[parent] -= 1
            if pending[parent] == 0:
                queue[tail] = parent
                tail += 1


@kernel
def _destinations(upstream, site_parent, cell_elements, element_count):
    """Each element's outlet is its cell with the largest upstream count (first in cell order on ties)."""
    outlet = np.full(element_count, -1, np.int64)
    for index in range(upstream.size):
        element = cell_elements[index]
        if outlet[element] < 0 or upstream[index] > upstream[outlet[element]]:
            outlet[element] = index
    destinations = np.full(element_count, -1, np.int64)
    for element in range(element_count):
        parent = site_parent[outlet[element]]
        if parent >= 0:
            destinations[element] = cell_elements[parent]
    return destinations
