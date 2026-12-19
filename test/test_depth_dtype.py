"""depth_dtype: every depth is the float64 depth rounded once to float32 or float16, written block by block."""

import tracemalloc
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from aquagraph._kernels import rendering as rendering_kernels
from aquagraph._kernels.rendering import as_depth_dtype
from aquagraph.rendering import render_depths
from aquagraph.terrain.hierarchy import build_depression_hierarchy, map_volume_depressions


def numpy_depths(levels, ground, labels, dtype):
    """The depth raster as NumPy computes it: float64 depth (+0.0 for zero), rounded once to dtype."""
    retained = labels > 0
    depth = np.zeros(ground.shape, dtype=dtype)
    positive = np.maximum(levels[labels[retained]] - ground[retained], 0) + 0.0
    depth[retained] = positive.astype(dtype)
    depth[~np.isfinite(ground)] = np.nan
    return depth


def render(levels, ground, labels, **kwargs):
    state = SimpleNamespace(capacity_graph=SimpleNamespace(ground_elevation_m=ground, leaf_labels=labels))
    with patch("aquagraph.rendering.leaf_water_levels", return_value=levels):
        return render_depths(state, **kwargs)


def random_render_case(rng):
    shape = tuple(int(size) for size in rng.integers(1, 60, size=2))
    leaf_count = int(rng.integers(1, 20))
    ground = rng.normal(0, 10, size=shape).astype(np.float32)
    ground[rng.random(shape) < 0.05] = np.nan
    ground[rng.random(shape) < 0.02] = np.inf
    ground[rng.random(shape) < 0.02] = -0.0
    ground[rng.random(shape) < 0.02] = 0.0
    labels = rng.integers(0, leaf_count + 1, size=shape).astype(rng.choice([np.uint16, np.uint32]))
    levels = rng.normal(0, 10, size=leaf_count + 1)
    levels[rng.random(levels.size) < 0.1] = -0.0
    return levels, ground, labels


def test_depth_dtype_is_float32_or_float16():
    for value in (np.float32, np.float16, np.dtype("<f2")):
        assert as_depth_dtype(value) == np.dtype(value)
    for value in (np.float64, "float16", None):
        with pytest.raises(ValueError, match="depth_dtype"):
            as_depth_dtype(value)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_render_rounds_the_float64_depth_once(dtype, monkeypatch):
    monkeypatch.setattr(rendering_kernels, "DEPTH_BLOCK_CELLS", 7)
    rng = np.random.default_rng(1)
    for case in range(200):
        levels, ground, labels = random_render_case(rng)
        expected = numpy_depths(levels, ground, labels, dtype)
        actual = render(levels, ground, labels, depth_dtype=dtype)
        assert actual.dtype == dtype and actual.shape == expected.shape, case
        np.testing.assert_array_equal(actual.view(np.uint8), expected.view(np.uint8), err_msg=str(case))


@pytest.mark.parametrize(
    ("dtype", "largest", "overflowing"), [(np.float32, 3e38, 1e39), (np.float16, 65519.0, 65520.0)],
)
def test_render_raises_when_a_finite_depth_overflows(dtype, largest, overflowing):
    labels, ground = np.ones((1, 1), np.uint16), np.zeros((1, 1), np.float32)
    assert render(np.array([0.0, largest]), ground, labels, depth_dtype=dtype)[0, 0] == dtype(largest)
    with pytest.raises(FloatingPointError):
        render(np.array([0.0, overflowing]), ground, labels, depth_dtype=dtype)


def test_a_large_render_needs_one_output_and_one_block():
    rng = np.random.default_rng(5)
    levels = np.concatenate(([0.0], rng.normal(0, 5, size=9)))
    ground = rng.normal(0, 5, size=(2000, 2000)).astype(np.float32)
    labels = rng.integers(0, levels.size, size=ground.shape).astype(np.uint16)
    render(levels, ground[:5, :5], labels[:5, :5])
    tracemalloc.start()
    try:
        depth = render(levels, ground, labels)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= depth.nbytes + rendering_kernels.DEPTH_BLOCK_CELLS * 8 + 1_000_000
    np.testing.assert_array_equal(depth, numpy_depths(levels, ground, labels, np.float32))


def test_mapping_stores_depths_in_the_requested_dtype():
    hierarchy = build_depression_hierarchy([[5] * 5, [5, 0, 2, 1, 5], [5] * 5])
    for dtype in (np.float32, np.float16):
        mapping = map_volume_depressions(hierarchy, minimum_volume_m3=0.5, pixel_area_m2=1, depth_dtype=dtype)
        assert mapping.depth_at_spill_m.dtype == dtype
    with pytest.raises(ValueError, match="depth_dtype"):
        map_volume_depressions(hierarchy, minimum_volume_m3=0.5, pixel_area_m2=1, depth_dtype=np.float64)
