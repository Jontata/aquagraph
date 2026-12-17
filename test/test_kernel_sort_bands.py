"""The banded height sort of the volume filter equals one stable argsort, ties included."""

import numpy as np
import pytest

from aquagraph._kernels.hierarchy import _sorted_by_height


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("levels", [1, 3, 100_000])
def test_banded_sort_equals_stable_argsort(dtype, levels):
    rng = np.random.default_rng(levels)
    heights = (rng.integers(0, levels, size=60_000) * 0.25 - 3).astype(dtype)
    cells = np.sort(rng.choice(heights.size, size=40_000, replace=False)).astype(np.int32)
    expected = cells[np.argsort(heights[cells], kind="stable")]
    np.testing.assert_array_equal(_sorted_by_height(heights, cells), expected)
