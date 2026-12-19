"""Per-leaf height distributions and compressed level-volume curves of the capacity graph."""

import numpy as np

from . import kernel
from .grid import OUTSIDE_LABEL

CURVE_OK = 0
CURVE_NOT_INCREASING = 1
CURVE_ERROR_BOUND = 2
ERROR_BOUND_M = 0.01
COMPRESSION_TOLERANCE_M = ERROR_BOUND_M * (1 - 1e-10)


@kernel
def leaf_level_distributions(heights, labels, top_levels):
    """Sorted distinct heights and cell counts per leaf, counting cells at or below the leaf's top level.

    Returns (offsets, levels, frequencies, lowest): leaf l owns levels[offsets[l]:offsets[l + 1]], and
    lowest[l] is its lowest height over all its cells. Higher cells never reach a level-volume curve.
    """
    label_count = top_levels.size
    lowest = np.full(label_count, np.inf)
    starts = np.zeros(label_count + 1, np.int64)
    for cell in range(labels.size):
        label = labels[cell]
        if label != OUTSIDE_LABEL:
            lowest[label] = min(lowest[label], heights[cell])
            if heights[cell] <= top_levels[label]:
                starts[label + 1] += 1
    starts = np.cumsum(starts)
    by_label = np.empty(starts[-1], heights.dtype)
    cursor = starts[:-1].copy()
    for cell in range(labels.size):
        label = labels[cell]
        if label != OUTSIDE_LABEL and heights[cell] <= top_levels[label]:
            by_label[cursor[label]] = heights[cell]
            cursor[label] += 1

    offsets = np.zeros(label_count + 1, np.int64)
    levels = np.empty(by_label.size, np.float64)
    frequencies = np.zeros(by_label.size, np.int64)
    count = 0
    for label in range(1, label_count):
        segment = by_label[starts[label]:starts[label + 1]]
        segment.sort()
        for position in range(segment.size):
            if position == 0 or segment[position] != segment[position - 1]:
                levels[count] = segment[position]
                count += 1
            frequencies[count - 1] += 1
        offsets[label + 1] = count
    return offsets, levels[:count], frequencies[:count], lowest


@kernel
def merge_distributions(left_levels, left_frequencies, right_levels, right_frequencies):
    """Union of two sorted level distributions; counts of equal levels add."""
    levels = np.empty(left_levels.size + right_levels.size, np.float64)
    frequencies = np.empty(levels.size, np.int64)
    left = right = count = 0
    while left < left_levels.size or right < right_levels.size:
        right_done = right == right_levels.size
        if right_done or (left < left_levels.size and left_levels[left] <= right_levels[right]):
            level, frequency = left_levels[left], left_frequencies[left]
            left += 1
        else:
            level, frequency = right_levels[right], right_frequencies[right]
            right += 1
        if count > 0 and levels[count - 1] == level:
            frequencies[count - 1] += frequency
        else:
            levels[count], frequencies[count] = level, frequency
            count += 1
    return levels[:count], frequencies[:count]


@kernel
def level_volume_curve(levels, frequencies, low, high, baseline, pixel_area_m2):
    """(status, volumes, levels, error) of the compressed curve of a depression filling from low to high.

    Knots are low, every level strictly between and high; the volume at a knot is the volume below
    it, shifted so the first knot holds `baseline`.
    """
    between = levels[(levels > low) & (levels < high)]
    if high == low:
        knots = np.array([low])
    else:
        knots = np.concatenate((np.array([low]), between, np.array([high])))
    count_sum = np.concatenate((np.zeros(1, np.int64), np.cumsum(frequencies)))
    reference = levels[0]
    elevation_sum = np.concatenate((np.zeros(1), np.cumsum((levels - reference) * frequencies)))
    wet = np.searchsorted(levels, knots)
    volume = ((knots - reference) * count_sum[wet] - elevation_sum[wet]) * pixel_area_m2
    volume += baseline - volume[0]
    if not np.isfinite(volume).all() or np.any(np.diff(volume) <= 0):
        return CURVE_NOT_INCREASING, volume[:0], knots[:0], 0.0
    keep = _compression_keep(volume, knots)
    error = np.max(np.abs(np.interp(volume, volume[keep], knots[keep]) - knots))
    if error > ERROR_BOUND_M:
        return CURVE_ERROR_BOUND, volume[:0], knots[:0], error
    return CURVE_OK, volume[keep], knots[keep], error


@kernel
def _compression_keep(volume, level):
    """Knots to keep so that linear interpolation stays within the compression tolerance.

    Exact curves are linear between knots, so the largest deviation of a segment is at a knot.
    """
    keep = np.zeros(level.size, np.bool_)
    keep[0] = keep[-1] = True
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
        worst = np.argmax(errors)
        if errors[worst] > COMPRESSION_TOLERANCE_M:
            middle = first + 1 + worst
            keep[middle] = True
            pending.append((first, middle))
            pending.append((middle, last))
    return keep
