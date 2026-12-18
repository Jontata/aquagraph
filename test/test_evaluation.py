"""Aquagraph.evaluate, the compiled path for repeated layouts, against simulate's reference path."""

from unittest.mock import patch

import numpy as np
import pytest

from shapely.geometry import Point

from test_capture import (
    CORRIDOR, STORM_MM, TRANSFORM, cells, corridor_engine, engine, frame, prepared, random_landscape,
)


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
        assert result.exterior_m3 == model.last_simulation.exterior_outflow_m3
        assert result.generated_m3 == model.last_generated_volume_m3
        assert result.captured_m3 == 0
        assert result.retained_m3 == pytest.approx(model.last_simulation.retained_volume_m3, rel=1e-12, abs=1e-12)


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
            assert result.exterior_m3 == model.last_simulation.exterior_outflow_m3
            assert result.captured_m3 == pytest.approx(model.last_captured_volume_m3, rel=1e-12, abs=1e-12)
            assert result.retained_m3 == pytest.approx(
                model.last_simulation.retained_volume_m3, rel=1e-12, abs=1e-12,
            )
            assert result.generated_m3 == pytest.approx(
                result.captured_m3 + result.retained_m3 + result.exterior_m3, rel=1e-9,
            )
        checked += 1


def test_corridor_capture_and_reuse_across_calls():
    model = corridor_engine(observations=frame([cells(col, 1, col + 1, 2) for col in range(1, 10)]))
    first = model.evaluate(STORM_MM, flow_through_m3=[40.0, 20.0])
    assert first.captured_m3 == pytest.approx(60)
    assert model.evaluate(STORM_MM).captured_m3 == 0  # each call starts dry, with empty elements
    again = model.evaluate(STORM_MM, flow_through_m3=[40.0, 20.0])
    np.testing.assert_array_equal(again.depths_m, first.depths_m)
    assert (again.captured_m3, again.retained_m3, again.exterior_m3) == (
        first.captured_m3, first.retained_m3, first.exterior_m3,
    )


def test_float16_depths_and_no_observations():
    data = prepared(CORRIDOR)
    half = observed(data, depth_dtype=np.float16).evaluate(2000)
    assert half.depths_m.dtype == np.float16
    np.testing.assert_array_equal(half.depths_m, observed(data).evaluate(2000).depths_m.astype(np.float16))
    bare = engine(data).evaluate(2000)
    assert bare.depths_m.shape == (0,) and bare.retained_m3 > 0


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
