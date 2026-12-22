"""Aquagraph.evaluate, the compiled path for repeated layouts, against simulate's reference path."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from shapely.geometry import Point

from aquagraph._kernels import replay as kernels
from test_capture import (
    CORRIDOR, STORM_MM, TRANSFORM, cells, corridor_engine, engine, frame, prepared, random_landscape,
)

DRY_RIDGE = [[5] * 9, [5, 0, 2, 1, 5, 0, 8, 0, 5], [5] * 9]


def observed(data, sites=None, **kwargs):
    rows, cols = data.surface_mapping.shape
    points = frame([Point(TRANSFORM * (col + 0.5, row + 0.5)) for row in range(rows) for col in range(cols)])
    return engine(data, observations=points, capture_sites=sites, retain_raster=False, **kwargs)


@pytest.mark.parametrize("sites", [None, frame([cells(6, 1, 7, 2), cells(8, 1, 9, 2)])])
def test_without_capacities_evaluate_equals_simulate(sites):
    model = observed(prepared(CORRIDOR), sites)
    for rainfall in (0, 52, 2000, STORM_MM, 52):
        expected = model.simulate(rainfall)
        with patch("aquagraph.model.render_depths", side_effect=AssertionError("No raster rendering")):
            result = model.evaluate(rainfall)
        np.testing.assert_array_equal(result.depths_m, expected)
        assert result.outflow_m3 == model.last_simulation.outflow_m3
        assert result.generated_m3 == model.last_generated_volume_m3
        assert result.captured_m3 == 0
        assert result.ponded_m3 == pytest.approx(model.last_simulation.ponded_volume_m3, rel=1e-12, abs=1e-12)


def test_capture_layouts_evaluate_as_simulate_does():
    rng = np.random.default_rng(11)
    checked = 0
    while checked < 30:
        case = random_landscape(rng)
        if case is None:
            continue
        model = observed(*case)
        if not model.capture_sites.elements.leaf_ids.size:
            continue
        for _ in range(3):
            flow_through = rng.exponential(5, model.capture_sites.site_count) * (rng.random() < 0.8)
            footprint = rng.exponential(1, model.capture_sites.site_count) * (rng.random() < 0.5)
            rainfall = float(rng.choice([20, 100, 1000]))
            expected = model.simulate(rainfall, flow_through_m3=flow_through, footprint_m3=footprint)
            result = model.evaluate(rainfall, flow_through_m3=flow_through, footprint_m3=footprint)
            np.testing.assert_array_equal(result.depths_m, expected, err_msg=f"case {checked}")
            assert result.outflow_m3 == model.last_simulation.outflow_m3
            assert result.captured_m3 == pytest.approx(model.last_captured_volume_m3, rel=1e-12, abs=1e-12)
            assert result.ponded_m3 == pytest.approx(
                model.last_simulation.ponded_volume_m3, rel=1e-12, abs=1e-12,
            )
            assert result.generated_m3 == pytest.approx(
                result.captured_m3 + result.ponded_m3 + result.outflow_m3, rel=1e-9,
            )
        checked += 1


def test_corridor_capture_and_reuse_across_calls():
    model = corridor_engine(observations=frame([Point(TRANSFORM * (col + 0.5, 1.5)) for col in range(1, 10)]))
    first = model.evaluate(STORM_MM, flow_through_m3=[40.0, 20.0])
    assert first.captured_m3 == pytest.approx(60)
    assert model.evaluate(STORM_MM).captured_m3 == 0  # each call starts dry, with empty elements
    again = model.evaluate(STORM_MM, flow_through_m3=[40.0, 20.0])
    np.testing.assert_array_equal(again.depths_m, first.depths_m)
    assert (again.captured_m3, again.ponded_m3, again.outflow_m3) == (
        first.captured_m3, first.ponded_m3, first.outflow_m3,
    )


def test_float16_depths_and_no_observations():
    data = prepared(CORRIDOR)
    half = observed(data, depth_dtype=np.float16).evaluate(2000)
    assert half.depths_m.dtype == np.float16
    np.testing.assert_array_equal(half.depths_m, observed(data).evaluate(2000).depths_m.astype(np.float16))
    bare = engine(data).evaluate(2000)
    assert bare.depths_m.shape == (0,) and bare.ponded_m3 > 0


@pytest.mark.parametrize("depth_dtype", [np.float32, np.float16])
def test_a_depth_overflowing_depth_dtype_raises(depth_dtype):
    model = observed(prepared(CORRIDOR), depth_dtype=depth_dtype)
    ground_far_below_ponds = np.full(model.observations.ground_m.size, -1e39)
    model.observations = replace(model.observations, ground_m=ground_far_below_ponds)
    for run_event in (model.simulate, model.evaluate):
        with pytest.raises(FloatingPointError):
            run_event(STORM_MM)


@pytest.mark.parametrize("depth_dtype", [np.float16, np.float32])
def test_permanently_dry_points_are_not_evaluated(depth_dtype):
    data = prepared(DRY_RIDGE)
    columns = [6, 2, 0, 4, 1, 2, 8, 5]
    points = frame([Point(TRANSFORM * (column + 0.5, 1.5)) for column in columns])
    model = engine(data, observations=points, retain_raster=False, depth_dtype=depth_dtype)
    raster = engine(data, depth_dtype=depth_dtype)
    floodable_indices = [1, 4, 5, 7]
    leaves = np.unique(model.observations.leaf_ids[floodable_indices])
    for rainfall in (0, 52, 2000, 1_000_000, 0):
        expected = raster.simulate(rainfall)[1, columns]
        np.testing.assert_array_equal(model.simulate(rainfall), expected)
        with patch("aquagraph.evaluation.kernels.observation_depths", wraps=kernels.observation_depths) as query:
            result = model.evaluate(rainfall)
        np.testing.assert_array_equal(result.depths_m, expected)
        np.testing.assert_array_equal(query.call_args.args[0], leaves)
        assert query.call_args.args[1].size == len(floodable_indices)
        assert result.depths_m.dtype == depth_dtype
    assert raster.simulate(1_000_000)[1, 2] > 0  # This point floods only after its depression merges.


@pytest.mark.parametrize("columns", [[], [0, 4, 6, 8]])
def test_no_floodable_points_require_no_observed_pond_levels(columns):
    data = prepared(DRY_RIDGE)
    points = frame([Point(TRANSFORM * (column + 0.5, 1.5)) for column in columns])
    model = engine(data, observations=points, retain_raster=False)
    with patch("aquagraph.observations.leaf_water_levels", side_effect=AssertionError("No floodable points")):
        np.testing.assert_array_equal(model.simulate(1_000_000), np.zeros(len(columns)))
    with patch("aquagraph.evaluation.kernels.observation_depths", wraps=kernels.observation_depths) as query:
        result = model.evaluate(1_000_000)
    assert query.call_args.args[0].size == query.call_args.args[1].size == 0
    np.testing.assert_array_equal(result.depths_m, np.zeros(len(columns)))
    assert result.ponded_m3 > 0


def test_capacities_need_sites_and_are_validated():
    with pytest.raises(ValueError, match="capture_sites"):
        engine(prepared(CORRIDOR)).evaluate(52, flow_through_m3=[1.0])
    model = corridor_engine()
    for capacities in ([-1.0, 0.0], [np.nan, 0.0], [1.0]):
        with pytest.raises(ValueError):
            model.evaluate(52, flow_through_m3=capacities)
        with pytest.raises(ValueError):
            model.evaluate(52, footprint_m3=capacities)
    for rainfall in (-1.0, np.nan, True):
        with pytest.raises(ValueError):
            model.evaluate(rainfall)
