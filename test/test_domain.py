import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from aquagraph import Aquagraph, LandscapeInputs
from aquagraph.preparation.domain import select_domain
from aquagraph.terrain import build_depression_map


TRANSFORM = from_origin(500000, 6300000, 1, 1)


def frame(geometries):
    return gpd.GeoDataFrame(geometry=geometries, crs=25832)


def cell(column):
    x, y = TRANSFORM * (column, 1)
    return box(x + 0.1, y - 0.9, x + 0.9, y - 0.1)


@pytest.fixture
def inputs(tmp_path):
    elevation = np.full((3, 11), 9, dtype=np.float32)
    elevation[1] = [0, 0, 3, 1, 5, 0, 6, 0, 2, 0, 0]
    path = tmp_path / "terrain.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=3, width=11, count=1,
        dtype="float32", crs=25832, transform=TRANSFORM, nodata=np.nan,
        tiled=True, blockxsize=16, blockysize=16,
    ) as target:
        target.write(elevation, 1)
    return LandscapeInputs(
        path, frame([]),
        gpd.GeoDataFrame({"width_m": []}, geometry=[], crs=25832),
    )


@pytest.mark.parametrize("column,expected_leaves", [(3, 2), (5, 1)])
def test_boundary_retains_upstream_spill_but_omits_independent_and_downstream_basins(
    inputs, column, expected_leaves,
):
    boundary = frame([cell(column)])
    reference = Aquagraph(inputs, minimum_depression_volume_m3=0.1)
    selected = Aquagraph(
        inputs, simulation_boundaries=boundary, minimum_depression_volume_m3=0.1,
    )
    assert reference.capacity_graph.leaf_count == 3
    assert selected.capacity_graph.leaf_count == expected_leaves
    assert selected.transform == reference.transform
    assert selected.depression_map.valid_mask.shape == (3, 11)
    assert not selected.depression_map.valid_mask[1, 7]
    for rainfall in (0, 52, 2000, 10000):
        expected = reference.simulate(rainfall)
        actual = selected.simulate(rainfall)
        keep = selected.depression_map.valid_mask
        np.testing.assert_array_equal(actual[keep], expected[keep])
        assert np.isnan(actual[~keep]).all()
        assert selected.last_generated_volume_m3 <= reference.last_generated_volume_m3


def test_boundary_preserves_merge_siblings_and_their_runoff(inputs):
    with rasterio.open(inputs.terrain, "r+") as target:
        elevation = target.read(1)
        elevation[1] = [9, 1, 3, 6, 5, 4, 3, 2, 1, 0, 9]
        target.write(elevation, 1)
    reference = Aquagraph(inputs, minimum_depression_volume_m3=0.1)
    selected = Aquagraph(
        inputs, simulation_boundaries=frame([cell(1)]), minimum_depression_volume_m3=0.1,
    )
    assert selected.capacity_graph.leaf_count == 2
    assert any(node.children for node in selected.capacity_graph.nodes)
    for rainfall in (52, 2000, 10000):
        expected = reference.simulate(rainfall)
        actual = selected.simulate(rainfall)
        keep = selected.depression_map.valid_mask
        np.testing.assert_array_equal(actual[keep], expected[keep])


def test_upstream_selection_is_transitive_across_separate_spill_trees(inputs):
    elevation = np.full((3, 15), 12, dtype=np.float32)
    elevation[1] = [0, 0, 2, 0, 4, 0, 6, 0, 8, 0, 9, 0, 1, 0, 0]
    with rasterio.open(inputs.terrain) as source:
        profile = source.profile
    profile["width"] = 15
    with rasterio.open(inputs.terrain, "w", **profile) as target:
        target.write(elevation, 1)
    reference = Aquagraph(inputs, minimum_depression_volume_m3=0.1)
    selected = Aquagraph(
        inputs, simulation_boundaries=frame([cell(3)]), minimum_depression_volume_m3=0.1,
    )
    assert reference.capacity_graph.leaf_count == 5
    assert selected.capacity_graph.leaf_count == 4
    keep = selected.depression_map.valid_mask
    assert keep[1, 9]
    assert not keep[1, 11]
    np.testing.assert_array_equal(selected.simulate(10000)[keep], reference.simulate(10000)[keep])


def test_selected_graph_keeps_capture_paths_and_roundtrips_without_rasters(inputs, tmp_path):
    observations = frame([Point(TRANSFORM * (3.5, 1.5))])
    sites = frame([cell(5)])
    options = dict(
        minimum_depression_volume_m3=0.1, observations=observations,
        capture_sites=sites, retain_raster=False,
    )
    reference = Aquagraph(inputs, **options)
    selected = Aquagraph(inputs, simulation_boundaries=frame([cell(3)]), **options)
    assert selected.capacity_graph.leaf_count == 2
    path = tmp_path / "selected.pkl"
    selected.save(path)
    loaded = Aquagraph.load(path)
    for rainfall, capacity in ((52, 0), (2000, 0.5), (10000, 50)):
        capacities = dict(flow_through_m3=[capacity], footprint_m3=[capacity / 2])
        expected = reference.evaluate(rainfall, **capacities)
        for model in (selected, loaded):
            actual = model.evaluate(rainfall, **capacities)
            np.testing.assert_array_equal(actual.depths_m, expected.depths_m)
            np.testing.assert_array_equal(model.simulate(rainfall, **capacities), expected.depths_m)
            assert actual.generated_m3 == pytest.approx(
                actual.captured_m3 + actual.stored_m3 + actual.ponded_m3 + actual.outflow_m3,
            )


def test_explicit_observations_also_retain_their_hydrological_dependencies(inputs):
    observations = frame([Point(TRANSFORM * (7.5, 1.5))])
    selected = Aquagraph(
        inputs, simulation_boundaries=frame([cell(5)]),
        minimum_depression_volume_m3=0.1, observations=observations, retain_raster=False,
    )
    reference = Aquagraph(
        inputs, minimum_depression_volume_m3=0.1,
        observations=observations, retain_raster=False,
    )
    assert selected.capacity_graph.leaf_count == 2
    np.testing.assert_array_equal(selected.simulate(10000), reference.simulate(10000))


def test_transfer_endpoints_do_not_retain_unrelated_catchments_along_the_pipe(inputs):
    observations = frame([Point(TRANSFORM * (3.5, 1.5))])
    transfers = frame([LineString([TRANSFORM * (3.5, 1.5), TRANSFORM * (9.5, 1.5)])])
    options = dict(
        minimum_depression_volume_m3=0.1, observations=observations,
        transfer_sites=transfers, retain_raster=False,
    )
    reference = Aquagraph(inputs, **options)
    selected = Aquagraph(inputs, simulation_boundaries=frame([cell(3)]), **options)
    assert selected.capacity_graph.leaf_count == 2
    for rainfall in (52, 2000, 10000):
        expected = reference.evaluate(rainfall, transfer_m3=[1])
        actual = selected.evaluate(rainfall, transfer_m3=[1])
        np.testing.assert_array_equal(actual.depths_m, expected.depths_m)


def test_selection_renumbers_the_input_grids_without_copying_them():
    elevation = np.array([[9, 9, 9, 9, 9], [9, 0, 9, 1, 9], [9, 9, 9, 9, 9]], dtype=np.float32)
    full = build_depression_map(elevation, minimum_volume_m3=0.1, pixel_area_m2=1)

    selected = select_domain(full, frame([cell(3)]), TRANSFORM, "EPSG:25832")

    assert len(full.catchments) == 2
    assert selected.catchment_labels is full.catchment_labels
    assert selected.capacity_graph.leaf_labels is full.catchment_labels
    assert selected.catchment_labels[1, 3] == selected.depression_labels[1, 3] == 1
    assert np.isnan(selected.depth_at_spill_m[1, 1])
