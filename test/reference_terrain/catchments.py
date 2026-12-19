"""Map eight-neighbor downhill flow, routing equal-height plateaus to outlets."""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class _FlowMapping:
    """C-order indices; -1 means NoData/outside, label 0 means NoData/outlet."""

    flow_to: NDArray[np.int64]
    cell_sinks: NDArray[np.int64]
    basin_labels: NDArray[np.int64]


def _map_downhill(
    elevation: ArrayLike, open_boundary_mask: NDArray[np.bool_] | None = None,
) -> _FlowMapping:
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
    index_dtype = np.int32 if heights.size <= np.iinfo(np.int32).max else np.int64
    indices = np.arange(heights.size, dtype=index_dtype).reshape(heights.shape)
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    flow_to = indices.copy()
    has_equal = np.zeros(heights.shape, dtype=bool)

    for row_start in range(0, height, 128):
        row_stop = min(row_start + 128, height)
        lowest = heights[row_start:row_stop].copy()
        for dy, dx in offsets:
            start = max(row_start, -dy)
            stop = min(row_stop, height - dy)
            if start >= stop:
                continue
            left = max(0, -dx)
            right = min(width, width - dx)
            cells = np.s_[start:stop, left:right]
            adjacent = np.s_[start + dy:stop + dy, left + dx:right + dx]
            neighbor_heights = heights[adjacent]
            comparable = valid[cells] & valid[adjacent]
            selected = np.zeros_like(comparable)
            np.equal(heights[cells], neighbor_heights, out=selected, where=comparable)
            has_equal[cells] |= selected

            lowest_cells = lowest[start - row_start:stop - row_start, left:right]
            np.less(neighbor_heights, lowest_cells, out=selected, where=comparable)
            np.copyto(lowest_cells, neighbor_heights, where=selected)
            np.copyto(flow_to[cells], indices[adjacent], where=selected)

    flow_to[[0, -1], :] = heights.size
    flow_to[:, [0, -1]] = heights.size
    if open_boundary_mask is not None:
        flow_to[np.ma.filled(open_boundary_mask, False)] = heights.size
    flow_to[~valid] = -1
    flow_to[has_equal] = -1

    flat_flow = flow_to.ravel()
    flat_heights = heights.ravel()
    flat_valid = valid.ravel()
    visited = np.zeros(heights.size, dtype=bool)

    def neighbors(index: int) -> Iterator[int]:
        row, col = divmod(index, width)
        for dy, dx in offsets:
            if 0 <= row + dy < height and 0 <= col + dx < width:
                yield (row + dy) * width + col + dx

    for start in np.flatnonzero(has_equal):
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

    sinks = np.append(np.where(valid, flow_to, indices).ravel(), index_dtype(heights.size))
    del indices
    while True:
        downstream = sinks[sinks]
        if np.array_equal(downstream, sinks):
            break
        sinks = downstream
    roots = sinks[:-1].reshape(heights.shape)
    cell_sinks = np.where(valid & (roots < heights.size), roots, -1)
    del roots, sinks, downstream
    flow_to[flow_to == heights.size] = -1
    labels = np.zeros(heights.shape, dtype=np.int64)
    drains_to_sink = valid & (cell_sinks >= 0)
    _, inverse = np.unique(cell_sinks[drains_to_sink], return_inverse=True)
    labels[drains_to_sink] = inverse + 1
    return _FlowMapping(
        flow_to.astype(np.int64, copy=False), cell_sinks.astype(np.int64, copy=False), labels,
    )
