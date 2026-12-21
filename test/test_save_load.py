"""Aquagraph.save and Aquagraph.load: a graph-only engine round trip."""

import pickle

import numpy as np
import pytest
from shapely.geometry import Point

from aquagraph import Aquagraph
from aquagraph.model import SAVE_FORMAT
from test_capture import CORRIDOR, STORM_MM, TRANSFORM, cells, engine, frame, prepared

LAYOUTS = [(None, None), ([40.0, 20.0], None), ([5.0, 0.0], [1.0, 3.0])]
RAINFALLS_MM = (0, 52, STORM_MM, 2000)


def graph_only():
    data = prepared(CORRIDOR)
    rows, cols = data.surface_mapping.shape
    points = frame([Point(TRANSFORM * (col + 0.5, row + 0.5)) for row in range(rows) for col in range(cols)])
    sites = frame([cells(6, 1, 7, 2), cells(8, 1, 9, 2)])
    return engine(data, observations=points, capture_sites=sites, retain_raster=False)


def assert_same_events(loaded, original):
    for flow_through, footprint in LAYOUTS:
        for rainfall in RAINFALLS_MM:
            kwargs = {"flow_through_m3": flow_through, "footprint_m3": footprint}
            np.testing.assert_array_equal(loaded.simulate(rainfall, **kwargs), original.simulate(rainfall, **kwargs))
            assert loaded.last_captured_volume_m3 == original.last_captured_volume_m3
            assert loaded.last_generated_volume_m3 == original.last_generated_volume_m3
            expected, actual = original.evaluate(rainfall, **kwargs), loaded.evaluate(rainfall, **kwargs)
            np.testing.assert_array_equal(actual.depths_m, expected.depths_m)
            assert (actual.generated_m3, actual.captured_m3, actual.ponded_m3, actual.outflow_m3) == (
                expected.generated_m3, expected.captured_m3, expected.ponded_m3, expected.outflow_m3,
            )


def test_loaded_engine_is_fresh_and_simulates_and_evaluates_as_the_original(tmp_path):
    original = graph_only()
    original.simulate(STORM_MM, flow_through_m3=[40.0, 20.0])
    original.evaluate(STORM_MM, flow_through_m3=[40.0, 20.0])
    original.save(tmp_path / "engine.pkl")
    loaded = Aquagraph.load(tmp_path / "engine.pkl")
    assert "_evaluator" not in loaded.__dict__ and loaded.last_simulation is None
    assert loaded.last_captured_volume_m3 == loaded.last_generated_volume_m3 == 0.0
    assert_same_events(loaded, original)


def test_engines_with_rasters_are_not_saved(tmp_path):
    with pytest.raises(ValueError, match="graph-only"):
        engine(prepared(CORRIDOR)).save(tmp_path / "engine.pkl")
    assert not (tmp_path / "engine.pkl").exists()


@pytest.mark.parametrize("saved", [
    {"format": SAVE_FORMAT - 1, "state": {}}, {"format": SAVE_FORMAT + 1, "state": {}}, {"state": {}}, [1, 2],
])
def test_files_of_another_format_are_refused(tmp_path, saved):
    path = tmp_path / "engine.pkl"
    path.write_bytes(pickle.dumps(saved))
    with pytest.raises(ValueError, match="save it again"):
        Aquagraph.load(path)
