"""Depth grids in float32 or float16, computed in float64 blocks that NumPy rounds once (Numba has no float16)."""

import numpy as np
from numba import prange
from numpy.typing import NDArray

from . import parallel_kernel
from .grid import OUTSIDE_LABEL

DEPTH_BLOCK_CELLS = 1 << 20


def as_depth_dtype(depth_dtype) -> np.dtype:
    if depth_dtype not in (np.float32, np.float16):
        raise ValueError("depth_dtype must be np.float32 or np.float16.")
    return np.dtype(depth_dtype)


def depth_grid(
    ground: NDArray[np.floating], labels: NDArray[np.unsignedinteger], levels: NDArray[np.float64],
    depth_dtype,
) -> NDArray[np.float32] | NDArray[np.float16]:
    """max(level - ground, 0) per cell in depth_dtype; NaN where the ground is not finite, 0 for label 0.

    Raises FloatingPointError when a finite depth overflows depth_dtype.
    """
    depth = np.empty(ground.size, as_depth_dtype(depth_dtype))
    block = np.empty(min(ground.size, DEPTH_BLOCK_CELLS))
    for start in range(0, ground.size, DEPTH_BLOCK_CELLS):
        values = block[:min(DEPTH_BLOCK_CELLS, ground.size - start)]
        _block_depths(ground.reshape(-1), labels.reshape(-1), levels, start, values)
        with np.errstate(over="raise"):
            depth[start:start + values.size] = values
    return depth.reshape(ground.shape)


@parallel_kernel
def _block_depths(ground, labels, levels, start, out):
    """depth_grid's float64 values of cells start, start + 1, ... into out."""
    for offset in prange(out.size):
        cell = start + offset
        if not np.isfinite(ground[cell]):
            out[offset] = np.nan
        elif labels[cell] == OUTSIDE_LABEL:
            out[offset] = 0.0
        else:
            depth = levels[labels[cell]] - np.float64(ground[cell])
            out[offset] = 0.0 if depth <= 0.0 else depth
