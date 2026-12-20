"""Numba kernels for the terrain stages; the only package that imports Numba.

Kernels take and return NumPy arrays and scalars, run without fastmath and reproduce the
reference implementation bit for bit (test/test_terrain_parity.py).
"""

import numpy as np
from numba import get_num_threads, njit
from numpy.typing import ArrayLike, NDArray

# Cached callers can enter parallel kernels without initializing Numba's runtime.
get_num_threads()

kernel = njit(cache=True, nogil=True)
parallel_kernel = njit(cache=True, nogil=True, parallel=True)


def index_dtype(cell_count: int) -> type[np.signedinteger]:
    """int32 for grids below 2**31 cells, else int64."""
    return np.int32 if cell_count <= np.iinfo(np.int32).max else np.int64


def as_heights(elevation: ArrayLike) -> NDArray[np.float32] | NDArray[np.float64]:
    """Float32 input stays float32 (comparisons are exact), anything else becomes float64.

    Masked cells become NaN; an unmasked array of the right dtype is not copied.
    """
    heights = np.ma.asarray(elevation)
    dtype = np.float32 if heights.dtype == np.float32 else np.float64
    return heights.astype(dtype, copy=False).filled(np.nan)
