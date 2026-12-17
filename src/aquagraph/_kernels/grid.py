"""Eight-neighbour addressing on flat C-order grids and the lowest crossings between labelled regions."""

import numpy as np

from . import kernel
from .sort import stable_argsort

OFF_GRID = -1
OUTSIDE_LABEL = 0
NEIGHBOR_ROWS = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
NEIGHBOR_COLS = np.array([-1, 0, 1, -1, 1, -1, 0, 1])
NEIGHBOR_COUNT = 8
FIRST_FORWARD = 4
RECENT_PAIRS = 4
INITIAL_PAIRS_PER_LABEL = 4


@kernel
def neighbor(row, col, step, height, width):
    """Index of neighbour number `step`, or OFF_GRID."""
    neighbor_row = row + NEIGHBOR_ROWS[step]
    neighbor_col = col + NEIGHBOR_COLS[step]
    if 0 <= neighbor_row < height and 0 <= neighbor_col < width:
        return neighbor_row * width + neighbor_col
    return OFF_GRID


@kernel
def adjacent_label_pairs(heights, labels, width, label_count):
    """Lowest crossing of every two adjacent labels, ordered by (spill, low label, high label).

    Two 8-adjacent valid cells with different labels cross at the higher of their heights; each
    pair keeps its smallest (spill, low-label cell, high-label cell). Returns lows, highs, float64
    spills, low cells and high cells.
    """
    lows, highs, spills, low_cells, high_cells = _collect_crossings(heights, labels, width, label_count)
    entries = _lowest_entry_per_pair(lows, highs, spills, low_cells, high_cells, label_count)
    entries = entries[stable_argsort(spills[entries])]
    return lows[entries], highs[entries], spills[entries], low_cells[entries], high_cells[entries]


@kernel
def _collect_crossings(heights, labels, width, label_count):
    """Crossings of forward neighbours (each adjacent cell pair once).

    A crossing of a pair among the last RECENT_PAIRS new pairs of its low label is merged at once,
    which removes most repeats along shared borders.
    """
    height = heights.size // width
    capacity = INITIAL_PAIRS_PER_LABEL * label_count + 1
    lows, highs = np.empty(capacity, labels.dtype), np.empty(capacity, labels.dtype)
    spills = np.empty(capacity, np.float64)
    low_cells, high_cells = np.empty(capacity, np.int64), np.empty(capacity, np.int64)
    recent_high = np.zeros((label_count, RECENT_PAIRS), labels.dtype)
    recent_entry = np.full((label_count, RECENT_PAIRS), -1, np.int64)
    next_slot = np.zeros(label_count, np.int64)
    count = 0
    for row in range(height):
        for col in range(width):
            cell = row * width + col
            if not np.isfinite(heights[cell]):
                continue
            for step in range(FIRST_FORWARD, NEIGHBOR_COUNT):
                other = neighbor(row, col, step, height, width)
                if other == OFF_GRID or labels[other] == labels[cell] or not np.isfinite(heights[other]):
                    continue
                low_cell, high_cell = (cell, other) if labels[cell] < labels[other] else (other, cell)
                low, high = labels[low_cell], labels[high_cell]
                crossing = (np.float64(max(heights[cell], heights[other])), low_cell, high_cell)
                entry = _recent_entry(recent_high, recent_entry, low, high)
                if entry >= 0:
                    if crossing < (spills[entry], low_cells[entry], high_cells[entry]):
                        spills[entry], low_cells[entry], high_cells[entry] = crossing
                    continue
                if count == lows.size:
                    lows, highs, spills = _grown(lows), _grown(highs), _grown(spills)
                    low_cells, high_cells = _grown(low_cells), _grown(high_cells)
                lows[count], highs[count] = low, high
                spills[count], low_cells[count], high_cells[count] = crossing
                slot = next_slot[low]
                recent_high[low, slot], recent_entry[low, slot] = high, count
                next_slot[low] = (slot + 1) % RECENT_PAIRS
                count += 1
    return lows[:count], highs[:count], spills[:count], low_cells[:count], high_cells[:count]


@kernel
def _recent_entry(recent_high, recent_entry, low, high):
    for slot in range(RECENT_PAIRS):
        if recent_entry[low, slot] >= 0 and recent_high[low, slot] == high:
            return recent_entry[low, slot]
    return -1


@kernel
def _grown(values):
    grown = np.empty(2 * values.size, values.dtype)
    grown[:values.size] = values
    return grown


@kernel
def _lowest_entry_per_pair(lows, highs, spills, low_cells, high_cells, label_count):
    """Entry of the smallest crossing of every distinct pair, ordered by (low, high)."""
    starts = np.zeros(label_count + 1, np.int64)
    for low in lows:
        starts[low + 1] += 1
    starts = np.cumsum(starts)
    by_low = np.empty(lows.size, np.int64)
    cursor = starts[:-1].copy()
    for entry in range(lows.size):
        by_low[cursor[lows[entry]]] = entry
        cursor[lows[entry]] += 1

    seen_by = np.full(label_count, -1, np.int64)
    best = np.empty(label_count, np.int64)
    unique_highs = np.empty(lows.size, highs.dtype)
    entries = np.empty(lows.size, np.int64)
    count = 0
    for low in range(label_count):
        first = count
        for entry in by_low[starts[low]:starts[low + 1]]:
            high = highs[entry]
            if seen_by[high] != low:
                seen_by[high], best[high] = low, entry
                unique_highs[count] = high
                count += 1
            elif (spills[entry], low_cells[entry], high_cells[entry]) < (
                spills[best[high]], low_cells[best[high]], high_cells[best[high]]
            ):
                best[high] = entry
        unique_highs[first:count].sort()
        for position in range(first, count):
            entries[position] = best[unique_highs[position]]
    return entries[:count]
