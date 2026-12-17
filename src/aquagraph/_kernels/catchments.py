"""Eight-neighbour steepest descent, plateau routing and sink labels on flat C-order grids."""

import numpy as np
from numba import prange

from . import kernel, parallel_kernel
from .grid import NEIGHBOR_COUNT, OFF_GRID, neighbor

OUTSIDE = -1
UNRESOLVED = -2
QUEUED = -3
UNKNOWN_SINK = -2


@kernel
def map_downhill(heights, width, open_boundary, flow_to, sink_indices, labels):
    """Fill flow_to (OUTSIDE for invalid and outside-draining cells), sink_indices and labels.

    A label is the 1-based rank of the cell's sink among all sinks in index order, or 0.
    An empty `open_boundary` means no open cells besides the grid border.
    """
    _steepest_descent(heights, width, open_boundary, flow_to)
    for start in range(heights.size):
        if flow_to[start] == UNRESOLVED:
            _route_plateau(start, heights, width, open_boundary, flow_to, sink_indices)
    _label_sinks(flow_to, sink_indices, labels)


@kernel
def _drains_outside(index, row, col, height, width, open_boundary):
    if row == 0 or row == height - 1 or col == 0 or col == width - 1:
        return True
    return open_boundary.size > 0 and open_boundary[index]


@parallel_kernel
def _steepest_descent(heights, width, open_boundary, flow_to):
    """Point each valid cell at its first strictly lowest neighbour, or at itself.

    Cells with an equal-height neighbour stay UNRESOLVED; border and open cells drain OUTSIDE.
    """
    height = heights.size // width
    for row in prange(height):
        for col in range(width):
            index = row * width + col
            level = heights[index]
            if not np.isfinite(level):
                flow_to[index] = OUTSIDE
                continue
            lowest, target, has_equal = level, index, False
            for step in range(NEIGHBOR_COUNT):
                other = neighbor(row, col, step, height, width)
                if other == OFF_GRID or not np.isfinite(heights[other]):
                    continue
                has_equal = has_equal or heights[other] == level
                if heights[other] < lowest:
                    lowest, target = heights[other], other
            if has_equal:
                flow_to[index] = UNRESOLVED
            elif _drains_outside(index, row, col, height, width, open_boundary):
                flow_to[index] = OUTSIDE
            else:
                flow_to[index] = target


@kernel
def _route_plateau(start, heights, width, open_boundary, flow_to, queue):
    """Drain the plateau whose smallest index is `start` through its lowest exit.

    The exit is the smallest (height, destination, source) edge, with -inf height for cells that
    drain outside; without one, `start` becomes the sink. The plateau then flows to the exit's
    source along a breadth-first tree. `queue` is scratch space of one index per cell.
    """
    height = heights.size // width
    level = heights[start]
    exit_edge = (np.inf, np.int64(OUTSIDE), np.int64(start))
    flow_to[start] = QUEUED
    queue[0] = start
    head, tail = 0, 1
    while head < tail:
        current = np.int64(queue[head])
        head += 1
        row, col = current // width, current % width
        candidate = (-np.inf, np.int64(OUTSIDE), current)
        if _drains_outside(current, row, col, height, width, open_boundary) and candidate < exit_edge:
            exit_edge = candidate
        for step in range(NEIGHBOR_COUNT):
            other = neighbor(row, col, step, height, width)
            if other == OFF_GRID or not np.isfinite(heights[other]):
                continue
            if heights[other] < level:
                candidate = (np.float64(heights[other]), other, current)
                if candidate < exit_edge:
                    exit_edge = candidate
            elif heights[other] == level and flow_to[other] == UNRESOLVED:
                flow_to[other] = QUEUED
                queue[tail] = other
                tail += 1

    exit_height, destination, root = exit_edge
    if exit_height == np.inf:
        destination = root
    flow_to[root] = destination
    queue[0] = root
    head, tail = 0, 1
    while head < tail:
        current = queue[head]
        head += 1
        for step in range(NEIGHBOR_COUNT):
            other = neighbor(current // width, current % width, step, height, width)
            if other != OFF_GRID and flow_to[other] == QUEUED:
                flow_to[other] = current
                queue[tail] = other
                tail += 1


@kernel
def _label_sinks(flow_to, sink_indices, labels):
    """Follow flow_to to each cell's sink (a self-pointing cell) and rank the sinks as labels.

    Each walk stops at the first cell with a known sink and writes the result back along its path.
    """
    rank = 0
    for index in range(flow_to.size):
        sink_indices[index] = UNKNOWN_SINK
        if flow_to[index] == index:
            rank += 1
            labels[index] = rank
        else:
            labels[index] = 0
    for start in range(flow_to.size):
        if sink_indices[start] != UNKNOWN_SINK:
            continue
        sink = _find_sink(start, flow_to, sink_indices)
        label = labels[sink] if sink != OUTSIDE else 0
        current = start
        while current != OUTSIDE and sink_indices[current] == UNKNOWN_SINK:
            sink_indices[current] = sink
            labels[current] = label
            current = flow_to[current]


@kernel
def _find_sink(start, flow_to, sink_indices):
    current = start
    while True:
        if sink_indices[current] != UNKNOWN_SINK:
            return sink_indices[current]
        target = flow_to[current]
        if target == current or target == OUTSIDE:
            return target
        current = target
