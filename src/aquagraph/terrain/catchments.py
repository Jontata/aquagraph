"""Map eight-neighbor downhill flow, routing equal-height plateaus to outlets."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._kernels import as_heights, index_dtype
from .._kernels.catchments import map_downhill


@dataclass(frozen=True)
class _DrainageMapping:
    """C-order index grids (int32, or int64 above 2**31 - 1 cells).

    -1 means NoData/outside, label 0 means NoData/outlet.
    """

    flow_to: NDArray[np.int32] | NDArray[np.int64]
    sink_indices: NDArray[np.int32] | NDArray[np.int64]
    labels: NDArray[np.int32] | NDArray[np.int64]


def _map_downhill(
    elevation: ArrayLike, open_boundary_mask: NDArray[np.bool_] | None = None,
) -> _DrainageMapping:
    """Route original-height plateaus downhill with an open outer boundary."""
    heights = as_heights(elevation)
    if heights.ndim != 2 or heights.size == 0:
        raise ValueError("Elevation must be a nonempty two-dimensional array.")
    if not np.isfinite(heights).any():
        raise ValueError("Elevation contains no valid pixels.")
    if open_boundary_mask is not None and (
        open_boundary_mask.shape != heights.shape or open_boundary_mask.dtype != np.bool_
    ):
        raise ValueError("open_boundary_mask must be a boolean grid matching elevation.")
    if open_boundary_mask is None:
        open_boundary = np.zeros(0, dtype=np.bool_)
    else:
        open_boundary = np.ascontiguousarray(np.ma.filled(open_boundary_mask, False)).reshape(-1)

    cell_count = heights.size
    flow_to, sink_indices, labels = (
        np.empty(cell_count, dtype=index_dtype(cell_count)) for _ in range(3)
    )
    map_downhill(
        np.ascontiguousarray(heights).reshape(-1), heights.shape[1], open_boundary,
        flow_to, sink_indices, labels,
    )
    return _DrainageMapping(
        flow_to.reshape(heights.shape), sink_indices.reshape(heights.shape),
        labels.reshape(heights.shape),
    )
