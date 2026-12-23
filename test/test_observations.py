from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import weakref
import gc

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import LineString, MultiPoint, MultiPolygon, Point, Polygon

from aquagraph import Aquagraph
from aquagraph.preparation.surfaces import add_surface_areas
from aquagraph.rendering import render_depths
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


def test_point_queries_equal_raster_including_merged_ponds_and_outside():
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


@pytest.mark.parametrize("depth_dtype", [np.float16, np.float32])
@pytest.mark.parametrize("columns", [[], [5, 2, 1, 2, 0, 3]])
def test_point_queries_preserve_order_duplicates_and_individual_depths(depth_dtype, columns):
    data = prepared()
    points = frame([Point(TRANSFORM * (col + 0.5, 1.5)) for col in columns])
    points.index = np.arange(len(points))[::-1]
    query = engine(data, observations=points, retain_raster=False, depth_dtype=depth_dtype)
    raster = engine(data, depth_dtype=depth_dtype)
    for rain in (0, 2000, 10000, 52):
        expected = raster.simulate(rain)[1, columns]
        simulated = query.simulate(rain)
        evaluated = query.evaluate(rain).depths_m
        assert simulated.dtype == evaluated.dtype == depth_dtype
        np.testing.assert_array_equal(simulated, expected)
        np.testing.assert_array_equal(evaluated, expected)


@pytest.mark.parametrize("ground_dtype", [np.float32, np.float64])
def test_point_registration_preserves_dem_ground_precision(ground_dtype):
    data = prepared()
    graph = data.depression_map.capacity_graph
    data.depression_map = replace(
        data.depression_map,
        capacity_graph=replace(graph, ground_elevation_m=graph.ground_elevation_m.astype(ground_dtype)),
    )
    query = engine(data, observations=frame([Point(TRANSFORM * (1.5, 1.5))]), retain_raster=False)
    assert query.observations.ground_m.dtype == ground_dtype
    np.testing.assert_array_equal(query.evaluate(2000).depths_m, query.simulate(2000))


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
])
def test_outside_point_observations_fail(geometry):
    with pytest.raises(ValueError, match="outside"):
        engine(prepared(), observations=frame([geometry]), retain_raster=False)


@pytest.mark.parametrize("geometry", [
    polygon(1, 1, 3, 2),
    MultiPolygon([polygon(1, 1, 3, 2)]),
    MultiPoint([Point(TRANSFORM * (1.5, 1.5)), Point(TRANSFORM * (2.5, 1.5))]),
    LineString([TRANSFORM * (1.5, 1.5), TRANSFORM * (2.5, 1.5)]),
])
def test_non_point_observations_are_rejected(geometry):
    with pytest.raises(ValueError, match="Point|points"):
        engine(prepared(), observations=frame([Point(TRANSFORM * (1.5, 1.5)), geometry]))


def test_rotated_grid_queries_match_raster():
    transform = TRANSFORM * Affine.rotation(20)
    data = prepared(transform=transform)
    query = engine(data, observations=frame([
        Point(transform * (1.5, 1.5)), Point(transform * (2.5, 1.5)),
    ]))
    raster = engine(data).simulate(2000)
    np.testing.assert_array_equal(query.simulate(2000), [raster[1, 1], raster[1, 2]])


def test_nodata_observation_is_not_silently_treated_as_dry():
    data = prepared()
    data.depression_map.valid_mask[1, 2] = False
    with pytest.raises(ValueError, match="NoData"):
        engine(data, observations=frame([
            Point(TRANSFORM * (1.5, 1.5)), Point(TRANSFORM * (2.5, 1.5)),
        ]), retain_raster=False)
