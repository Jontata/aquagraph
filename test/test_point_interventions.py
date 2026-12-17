from types import SimpleNamespace
from unittest.mock import patch
import weakref
import gc

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import Point, Polygon

from aquagraph import Aquagraph
from aquagraph.preparation.surfaces import add_surface_areas
from aquagraph.rendering import render_depths
from aquagraph.runoff import curve_number_runoff_mm
from aquagraph.terrain import build_depression_map


TRANSFORM = Affine.translation(500000, 6300000) * Affine.scale(1, -1)


def frame(geometries, **columns):
    return gpd.GeoDataFrame(columns, geometry=geometries, crs=25832)


def polygon(left, top, right, bottom, transform=TRANSFORM):
    return Polygon([transform * point for point in (
        (left, top), (right, top), (right, bottom), (left, bottom),
    )])


def prepared(classes=None, transform=TRANSFORM):
    elevation = np.array([[5] * 7, [5, 0, 2, 1, 3, 0, 5], [5] * 7], dtype=float)
    if classes is None:
        classes = np.ones(elevation.shape, dtype=np.uint16)
        classes[1, 1:4] = [3, 257, 2]
    depressions = add_surface_areas(build_depression_map(
        elevation, minimum_volume_m3=0.5, pixel_area_m2=1,
    ), classes)
    return SimpleNamespace(
        depression_map=depressions, transform=transform, crs="EPSG:25832",
        source_shape=elevation.shape, surface_mapping=classes,
    )


def engine(data, **kwargs):
    with patch("aquagraph.model.prepare_landscape", return_value=data):
        return Aquagraph(SimpleNamespace(soil=None), **kwargs)


def test_point_queries_equal_raster_including_merged_pools_and_exterior():
    data = prepared()
    points = frame([Point(TRANSFORM * (col + 0.5, 1.5)) for col in range(7)])
    raster = engine(data)
    query = engine(data, observations=points.to_crs(4326), retain_raster=False)
    assert query.depression_map is None
    assert query.capacity_graph.leaf_labels is None
    assert query.capacity_graph.ground_elevation_m is None
    for rain in (0, 52, 2000, 10000, 0, 52):
        expected = raster.simulate(rain)[1]
        no_rendering = AssertionError("No raster rendering")
        with patch("aquagraph.model.render_depths", side_effect=no_rendering):
            actual = query.simulate(rain)
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="retain_raster"):
        render_depths(query.last_simulation)


def test_float16_observations_equal_the_float16_raster():
    data = prepared()
    points = frame([Point(TRANSFORM * (col + 0.5, 1.5)) for col in range(7)])
    raster = engine(data, depth_dtype=np.float16).simulate(2000)
    observed = engine(data, observations=points, retain_raster=False, depth_dtype=np.float16).simulate(2000)
    assert observed.dtype == np.float16 and observed.any()
    np.testing.assert_array_equal(observed, raster[1])


def test_region_queries_preserve_maximum_and_exclude_all_roofs():
    data = prepared()
    data.surface_mapping[1, 5] = 256
    query = engine(data, observations=frame([polygon(1, 1, 6, 2)]), retain_raster=False)
    raster = engine(data)
    for rain in (0, 100, 2000):
        depths = raster.simulate(rain)[1, [1, 2, 4]]
        assert query.simulate(rain)[0] == depths.max()
    assert len(query.observations.leaf_ids) <= data.depression_map.capacity_graph.leaf_count


def test_graph_only_releases_preprocessing_grids():
    data = prepared()
    refs = [weakref.ref(data.surface_mapping), weakref.ref(data.depression_map.valid_mask),
            weakref.ref(data.depression_map.capacity_graph.leaf_labels),
            weakref.ref(data.depression_map.capacity_graph.ground_elevation_m)]
    query = engine(data, observations=frame([Point(TRANSFORM * (1.5, 1.5))]), retain_raster=False)
    del data
    gc.collect()  # unittest.mock retains its return value in a reference cycle.
    assert all(reference() is None for reference in refs)
    assert query.simulate(52).shape == (1,)


@pytest.mark.parametrize("geometry", [
    Point(0, 0), Point(500007, 6299999),
    polygon(0, 0, 8, 2), polygon(3, 1, 4, 2),
])
def test_invalid_or_roof_only_observations_fail(geometry):
    with pytest.raises(ValueError):
        engine(prepared(), observations=frame([geometry]), retain_raster=False)


def test_rotated_grid_queries_match_raster():
    transform = TRANSFORM * Affine.rotation(20)
    data = prepared(transform=transform)
    query = engine(data, observations=frame([
        Point(transform * (1.5, 1.5)), polygon(1, 1, 3, 2, transform),
    ]))
    raster = engine(data).simulate(2000)
    np.testing.assert_array_equal(query.simulate(2000), [raster[1, 1], raster[1, 1:3].max()])


def test_capture_only_road_runoff_sewer_classes_capacity_limit_and_event_reset():
    data = prepared()
    roads = frame([polygon(1, 1, 3, 2)], surface_area=[2.0])
    model = engine(data, runoff_roads=roads)
    model.simulate(100, road_capacities_m3=[0])
    generated = model.last_generated_volume_m3
    road_runoff = sum(curve_number_runoff_mm(100, cn) / 1000 for cn in (98, 85))
    for capacity in (0.02, 100, 0, 100):
        model.simulate(100, road_capacities_m3=[capacity])
        expected = sum(min(
            curve_number_runoff_mm(100, cn) / 1000, capacity / 2,
        ) for cn in (98, 85))
        assert model.last_captured_volume_m3 == pytest.approx(expected)
        state = model.last_simulation
        assert state.added_volume_m3 == pytest.approx(generated - expected)
        assert generated == pytest.approx(
            expected + state.retained_volume_m3 + state.exterior_outflow_m3,
        )
    assert model.last_captured_volume_m3 == pytest.approx(road_runoff)
    assert model.last_simulation.added_volume_m3 > 0  # Surrounding/roof runoff survives.
    model.simulate(0, road_capacities_m3=[100])
    assert model.last_captured_volume_m3 == 0


def test_overlapping_roads_cannot_capture_the_same_water_twice():
    data = prepared()
    road = polygon(1, 1, 3, 2)
    single = engine(data, runoff_roads=frame([road], surface_area=[2.0]))
    double = engine(data, runoff_roads=frame([road, road], surface_area=[2.0, 2.0]))
    np.testing.assert_array_equal(
        single.simulate(100, road_capacities_m3=[100]),
        double.simulate(100, road_capacities_m3=[100, 100]),
    )
    assert single.last_captured_volume_m3 == double.last_captured_volume_m3


def test_capacity_is_split_across_watersheds_and_unmapped_area_not_reassigned():
    data = prepared(classes=np.full((3, 7), 3, dtype=np.uint16))
    road = frame([polygon(1, 1, 6, 2)], surface_area=[10.0])
    model = engine(data, runoff_roads=road)
    assert len(set(model.road_capture.leaf_ids)) > 1
    assert model.road_capture.capacity_weights.sum() <= 0.5
    model.simulate(1000, road_capacities_m3=[0.1])
    assert model.last_captured_volume_m3 == pytest.approx(
        0.1 * model.road_capture.capacity_weights.sum(),
    )


def test_no_capture_of_incoming_spill_when_connected_road_generates_no_runoff():
    from dataclasses import replace
    classes = np.ones((3, 7), dtype=np.uint16)
    classes[1, 5] = 257
    data = prepared(classes=classes)
    model = engine(data, runoff_roads=frame([polygon(5, 1, 6, 2)], surface_area=[1.0]))
    model._runoff_model = replace(model._runoff_model, sewered_street_curve_number=1)
    baseline = model.simulate(2000)
    assert baseline[1, 5] > 0
    np.testing.assert_array_equal(model.simulate(2000, road_capacities_m3=[1000]), baseline)
    assert model.last_captured_volume_m3 == 0


def test_nodata_observation_is_not_silently_treated_as_dry():
    data = prepared()
    data.depression_map.valid_mask[1, 2] = False
    for geometry in (Point(TRANSFORM * (2.5, 1.5)), polygon(1, 1, 3, 2)):
        with pytest.raises(ValueError, match="NoData"):
            engine(data, observations=frame([geometry]), retain_raster=False)


@pytest.mark.parametrize("capacities", [[-1], [float("nan")], [float("inf")], [], [[1]]])
def test_invalid_capacities_preserve_last_successful_event(capacities):
    data = prepared()
    model = engine(data, runoff_roads=frame([polygon(1, 1, 3, 2)], surface_area=[2.0]))
    model.simulate(52, road_capacities_m3=[0.01])
    previous = model.last_simulation, model.last_captured_volume_m3, model.last_generated_volume_m3
    with pytest.raises(ValueError):
        model.simulate(100, road_capacities_m3=capacities)
    last = (model.last_simulation, model.last_captured_volume_m3, model.last_generated_volume_m3)
    assert last == previous
