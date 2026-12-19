"""Capture sites: what the compile maps, and the reference behaviour of capture elements in WaterSimulation.

Unknown ground has CN 100, so with pixel_area 1 every cell generates rainfall_mm / 1000 m3. The corridor terrain
has an upstream pool U (leaf 1, cols 1-3, 8 m3) that spills at 6 m into leaf D (cols 4-9) at cell (1, 4); site F
sits on (1, 6) and site G on (1, 8), so F takes cols 4-6 and U's spill, and G takes cols 7-8 and F's overflow.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import Polygon

from aquagraph import Aquagraph
from aquagraph.capture import CLASS_CODES
from aquagraph.preparation.surfaces import PAVED, SEWERED_PAVED, add_surface_areas
from aquagraph.rendering import leaf_water_levels
from aquagraph.routing import WaterSimulation
from aquagraph.runoff import curve_number_runoff_mm
from aquagraph.terrain import build_depression_map_and_drainage

TRANSFORM = Affine.translation(500000, 6300000) * Affine.scale(1, -1)
CORRIDOR = [[9] * 11, [9, 1, 3, 6, 5, 4, 3, 2, 1, 0, 9], [9] * 11]
POOL_U, LEAF_D = 1, 2
STORM_MM = 10_000  # 10 m3 per cell: U gets 30 m3, keeps 8 and spills 22 into F's path


def frame(geometries, **columns):
    return gpd.GeoDataFrame(columns, geometry=geometries, crs=25832)


def cells(left, top, right, bottom):
    return Polygon([TRANSFORM * point for point in ((left, top), (right, top), (right, bottom), (left, bottom))])


def prepared(elevation, classes=None, minimum_volume_m3=0.5):
    elevation = np.asarray(elevation, dtype=float)
    if classes is None:
        classes = np.where(np.isfinite(elevation), 1, 0).astype(np.uint16)
    depressions, drainage = build_depression_map_and_drainage(
        elevation, minimum_volume_m3=minimum_volume_m3, pixel_area_m2=1,
    )
    return SimpleNamespace(
        depression_map=add_surface_areas(depressions, classes), transform=TRANSFORM, crs="EPSG:25832",
        source_shape=elevation.shape, surface_mapping=classes, drainage=drainage,
    )


def engine(data, **kwargs):
    with patch("aquagraph.model.prepare_landscape", return_value=data):
        return Aquagraph(SimpleNamespace(soil=None), **kwargs)


def corridor_engine(**kwargs):
    return engine(prepared(CORRIDOR), capture_sites=frame([cells(6, 1, 7, 2), cells(8, 1, 9, 2)]), **kwargs)


def reference(model, rainfall_mm, flow_through_m3, footprint_m3=None):
    """The routed WaterSimulation of Aquagraph.simulate's capture path, with its per-element state."""
    sites = model.capture_sites
    direct, entering, _ = sites.inflows(
        sites.runoff(model._class_depths_m(rainfall_mm)), sites.site_vector(footprint_m3, "footprint_m3"),
    )
    simulation = WaterSimulation(
        model.capacity_graph, sites.elements, np.asarray(flow_through_m3)[sites.element_sites] * sites.capacity_weights,
    )
    leaves = range(1, model.capacity_graph.leaf_count + 1)
    result = simulation.add_water({leaf: direct[leaf] for leaf in leaves}, entering)
    return simulation, result


# Compile


def test_corridor_compile_maps_upstream_cells_spill_entry_and_destination():
    sites = corridor_engine().capture_sites
    graph = corridor_engine().capacity_graph
    assert (graph.leaf_count, graph.nodes[POOL_U - 1].spill_target_leaf_id) == (2, LEAF_D)
    f, g = 0, 1
    np.testing.assert_array_equal(sites.element_sites, [0, 1])
    np.testing.assert_array_equal(sites.elements.leaf_ids, [LEAF_D, LEAF_D])
    np.testing.assert_array_equal(sites.local_areas_m2.sum(axis=1), [3, 2])
    np.testing.assert_array_equal(sites.footprint_areas_m2.sum(axis=1), [1, 1])
    np.testing.assert_array_equal(sites.direct_areas_m2.sum(axis=1), [0, 3, 1])
    np.testing.assert_array_equal(sites.elements.destinations, [g, -1])
    assert sites.elements.spill_entries[POOL_U] == f
    np.testing.assert_array_equal(sites.capacity_weights, [1, 1])


def test_paths_continue_through_absorbed_micro_pits():
    # The pit at (1, 2) stores 0.5 m3 below its 3.5 m saddle, less than the 1 m3 threshold, so it is absorbed
    # and its water spills on toward the site at (1, 5).
    elevation = [[9] * 9, [9, 4, 3, 3.5, 2, 1.5, 1, 0, 9], [9] * 9]
    model = engine(prepared(elevation, minimum_volume_m3=1), capture_sites=frame([cells(5, 1, 6, 2)]))
    assert model.capacity_graph.leaf_count == 1
    assert model.capture_sites.local_areas_m2.sum() == 5


def test_first_site_owns_overlaps_and_roofs_are_not_site_cells():
    classes = np.where(np.isfinite(np.asarray(CORRIDOR, float)), 1, 0).astype(np.uint16)
    classes[1, 5] = 2
    model = engine(prepared(CORRIDOR, classes), capture_sites=frame([cells(4, 1, 7, 2), cells(6, 1, 8, 2)]))
    sites = model.capture_sites
    np.testing.assert_array_equal(sites.element_areas_m2, [2, 1])  # (1, 4) and (1, 6); (1, 7)
    np.testing.assert_array_equal(sites.local_areas_m2.sum(axis=1), [3, 1])


# Reference behaviour (notes/future_performance_tuning.md, "Tests")


@pytest.mark.parametrize("capacity", [0.0, 5.0, 30.0, 52.0, 100.0])
def test_an_element_keeps_at_most_its_capacity_and_its_inflow(capacity):
    model = corridor_engine()
    simulation, result = reference(model, STORM_MM, [capacity, 0.0])
    np.testing.assert_allclose(simulation.element_captured_m3, [min(capacity, 30 + 22), 0], atol=1e-12)
    model.simulate(STORM_MM, flow_through_m3=[capacity, 0.0])
    assert model.last_captured_volume_m3 == pytest.approx(min(capacity, 52))


def test_an_inactive_element_passes_its_full_inflow_on():
    model = corridor_engine(observations=frame([cells(col, 1, col + 1, 2) for col in range(1, 10)]))
    without = model.simulate(STORM_MM)
    retained, exterior = model.last_simulation.retained_volume_m3, model.last_simulation.exterior_outflow_m3
    np.testing.assert_allclose(model.simulate(STORM_MM, flow_through_m3=[0.0, 0.0]), without, rtol=1e-12)
    assert model.last_captured_volume_m3 == 0
    assert model.last_simulation.retained_volume_m3 == pytest.approx(retained, rel=1e-12)
    assert model.last_simulation.exterior_outflow_m3 == pytest.approx(exterior, rel=1e-12, abs=1e-12)


def test_the_downstream_element_receives_the_upstream_overflow_plus_its_own_inflow():
    for f_capacity, g_capacity in ((40.0, 20.0), (40.0, 100.0), (60.0, 1.0)):
        simulation, _ = reference(corridor_engine(), STORM_MM, [f_capacity, g_capacity])
        overflow = max(52 - f_capacity, 0)
        np.testing.assert_allclose(
            simulation.element_captured_m3, [min(f_capacity, 52), min(g_capacity, overflow + 20)], atol=1e-12,
        )


def test_flow_through_takes_spill_water_but_footprint_only_its_own_rain():
    model = corridor_engine()
    sites = model.capture_sites
    simulation = WaterSimulation(model.capacity_graph, sites.elements, [100.0, 0.0])
    simulation.add_water({POOL_U: 20.0})  # 8 stays in U, 12 spills over F
    np.testing.assert_allclose(simulation.element_captured_m3, [12, 0])
    model.simulate(STORM_MM, footprint_m3=[1000.0, 0.0])
    assert model.last_captured_volume_m3 == pytest.approx(10)  # rain on F's one cell, not the 22 m3 spill
    model.simulate(STORM_MM, flow_through_m3=[1000.0, 0.0])
    assert model.last_captured_volume_m3 == pytest.approx(52)


def test_footprint_overflow_passes_flow_through_elements_downstream():
    model = corridor_engine()
    model.simulate(STORM_MM, flow_through_m3=[0.0, 100.0], footprint_m3=[4.0, 0.0])
    assert model.last_captured_volume_m3 == pytest.approx(4 + (52 - 4) + 20)


def random_landscape(rng):
    rows, cols = (int(n) for n in rng.integers(6, 40, size=2))
    elevation = rng.normal(size=(rows, cols))
    for _ in range(int(rng.integers(1, 4))):
        elevation = (elevation + np.roll(elevation, 1, 0) + np.roll(elevation, 1, 1)) / 3
    elevation = (elevation * rng.choice([2.0, 10.0])).round(int(rng.integers(1, 3)))
    classes = rng.choice(np.array([1, 2, 3], np.uint16), size=elevation.shape, p=[0.6, 0.15, 0.25])
    try:
        data = prepared(elevation, classes, minimum_volume_m3=float(rng.choice([0.05, 0.5])))
    except (ValueError, RuntimeError):
        return None
    sites = []
    for _ in range(int(rng.integers(1, 8))):
        top, left = int(rng.integers(0, rows - 1)), int(rng.integers(0, cols - 1))
        sites.append(cells(left, top, left + int(rng.integers(1, 6)), top + int(rng.integers(1, 4))))
    return data, frame(sites)


@pytest.fixture(scope="module")
def random_cases():
    rng = np.random.default_rng(20261218)
    cases = []
    while len(cases) < 60:
        case = random_landscape(rng)
        if case is None:
            continue
        model = engine(case[0], capture_sites=case[1])
        if model.capture_sites.elements.leaf_ids.size:
            sites = model.capture_sites.site_count
            rainfall = float(rng.choice([20, 100, 1000]))
            cases.append((model, rng.exponential(5, sites), rng.exponential(2, sites), rainfall))
    return cases


def test_random_layouts_conserve_water_and_respect_capacities(random_cases):
    for index, (model, flow_through, footprint, rainfall) in enumerate(random_cases):
        model.simulate(rainfall, flow_through_m3=flow_through, footprint_m3=footprint)
        result = model.last_simulation
        assert model.last_generated_volume_m3 == pytest.approx(
            model.last_captured_volume_m3 + result.retained_volume_m3 + result.exterior_outflow_m3, rel=1e-9,
        ), f"case {index}"
        simulation, _ = reference(model, rainfall, flow_through, footprint)
        sites = model.capture_sites
        capacities = flow_through[sites.element_sites] * sites.capacity_weights
        assert (simulation.element_captured_m3 <= capacities + 1e-12).all()


def test_permuting_arrival_order_gives_the_same_final_state_apart_from_sibling_exchanges(random_cases):
    """Elements and root spills are order-independent; a spill between merging siblings is not (next test).

    Every non-root node spills into its sibling across their merge saddle. Whichever sibling fills first spills
    into the other, so with elements on those paths the result follows the processing order. Here those spills
    pass no elements, and adding each leaf's and element's water as its own batch, in random order, must end in
    the state of one batch.
    """
    rng = np.random.default_rng(3)
    for index, (model, flow_through, footprint, rainfall) in enumerate(random_cases):
        sites, graph = model.capture_sites, model.capacity_graph
        roots = np.array([0, *(node.parent_id == 0 for node in graph.nodes)], dtype=bool)
        elements = replace(sites.elements, spill_entries=np.where(roots, sites.elements.spill_entries, -1))
        direct, entering, _ = sites.inflows(sites.runoff(model._class_depths_m(rainfall)), footprint)
        capacities = flow_through[sites.element_sites] * sites.capacity_weights
        together = WaterSimulation(graph, elements, capacities)
        expected = together.add_water({leaf: direct[leaf] for leaf in range(1, graph.leaf_count + 1)}, entering)
        arrivals = [("leaf", leaf) for leaf in range(1, graph.leaf_count + 1)]
        arrivals += [("element", element) for element in range(entering.size)]
        apart = WaterSimulation(graph, elements, capacities)
        for kind, key in (arrivals[position] for position in rng.permutation(len(arrivals))):
            if kind == "leaf":
                result = apart.add_water({key: direct[key]})
            else:
                alone = np.zeros(entering.size)
                alone[key] = entering[key]
                result = apart.add_water({}, alone)
        np.testing.assert_allclose(
            apart.element_captured_m3, together.element_captured_m3, atol=1e-9, err_msg=f"case {index}",
        )
        np.testing.assert_allclose(leaf_water_levels(result), leaf_water_levels(expected), atol=1e-9)
        assert result.retained_volume_m3 == pytest.approx(expected.retained_volume_m3, rel=1e-9, abs=1e-9)
        assert result.cumulative_exterior_outflow_m3 == pytest.approx(
            expected.cumulative_exterior_outflow_m3, rel=1e-9, abs=1e-9,
        ), f"case {index}"


def test_a_spill_between_merging_siblings_passes_the_elements_of_the_sibling_that_fills_last():
    """U and D merge at 6 m. If U fills first its overflow crosses F; if D fills first, D spills into U."""
    model = corridor_engine()
    graph, sites = model.capacity_graph, model.capture_sites
    first_u = WaterSimulation(graph, sites.elements, [100.0, 0.0])
    first_u.add_water({POOL_U: 20.0})
    first_u.add_water({LEAF_D: 40.0})
    first_d = WaterSimulation(graph, sites.elements, [100.0, 0.0])
    first_d.add_water({LEAF_D: 40.0})
    last = first_d.add_water({POOL_U: 20.0})
    np.testing.assert_allclose(first_u.element_captured_m3, [12, 0])
    np.testing.assert_allclose(first_d.element_captured_m3, [0, 0])
    assert last.nodes[2].active  # merged either way


# Footprint capture reproduces the RoadCapture it replaced: the expected values of its tests, unchanged.


def road_landscape(classes=None):
    elevation = np.array([[5] * 7, [5, 0, 2, 1, 3, 0, 5], [5] * 7], dtype=float)
    if classes is None:
        classes = np.ones(elevation.shape, dtype=np.uint16)
        classes[1, 1:4] = [3, 257, 2]
    return prepared(elevation, classes)


def test_footprint_capture_of_road_runoff_by_sewer_class_up_to_capacity():
    model = engine(road_landscape(), capture_sites=frame([cells(1, 1, 3, 2)], surface_area=[2.0]))
    model.simulate(100, footprint_m3=[0])
    generated = model.last_generated_volume_m3
    road_runoff = sum(curve_number_runoff_mm(100, cn) / 1000 for cn in (98, 85))
    for capacity in (0.02, 100, 0, 100):
        model.simulate(100, footprint_m3=[capacity])
        expected = sum(min(curve_number_runoff_mm(100, cn) / 1000, capacity / 2) for cn in (98, 85))
        assert model.last_captured_volume_m3 == pytest.approx(expected)
        state = model.last_simulation
        assert state.added_volume_m3 == pytest.approx(generated - expected)
        assert generated == pytest.approx(expected + state.retained_volume_m3 + state.exterior_outflow_m3)
    assert model.last_captured_volume_m3 == pytest.approx(road_runoff)
    assert model.last_simulation.added_volume_m3 > 0  # Surrounding/roof runoff survives.
    model.simulate(0, footprint_m3=[100])
    assert model.last_captured_volume_m3 == 0


def test_footprint_capture_of_paved_runoff_uses_the_paved_classes():
    classes = np.ones((3, 7), dtype=np.uint16)
    classes[1, 1:4] = [PAVED, SEWERED_PAVED, 2]
    model = engine(road_landscape(classes), capture_sites=frame([cells(1, 1, 3, 2)], surface_area=[2.0]))
    paved_column, sewered_column = CLASS_CODES.index(PAVED), CLASS_CODES.index(SEWERED_PAVED)
    footprint = model.capture_sites.footprint_areas_m2.sum(axis=0)
    np.testing.assert_array_equal(footprint[[paved_column, sewered_column]], [1, 1])
    model._runoff_model = replace(model._runoff_model, paved_curve_number=90, sewered_paved_curve_number=70)
    model.simulate(100, footprint_m3=[100])
    expected = sum(curve_number_runoff_mm(100, cn) / 1000 for cn in (90, 70))
    assert model.last_captured_volume_m3 == pytest.approx(expected)


def test_footprint_capture_matches_road_capture_levels():
    data = road_landscape()
    model = engine(data, capture_sites=frame([cells(1, 1, 3, 2)], surface_area=[2.0]))
    for rainfall, capacity in ((52, 0.01), (100, 0.05), (2000, 1.0)):
        model.simulate(rainfall, footprint_m3=[capacity])
        captured = model.last_captured_volume_m3
        volumes = model._runoff_model.leaf_volumes_m3(model.capacity_graph, rainfall)
        street = (curve_number_runoff_mm(rainfall, 98), curve_number_runoff_mm(rainfall, 85))
        by_leaf = {1: sum(min(depth / 1000, capacity / 2) for depth in street)}  # both road cells are in leaf 1
        assert captured == pytest.approx(by_leaf[1])
        expected = WaterSimulation(model.capacity_graph).add_water(
            {leaf: volume - by_leaf.get(leaf, 0) for leaf, volume in volumes.items()},
        )
        np.testing.assert_allclose(
            leaf_water_levels(model.last_simulation), leaf_water_levels(expected), rtol=1e-12,
        )


def test_overlapping_sites_cannot_capture_the_same_water_twice():
    data = road_landscape()
    road = cells(1, 1, 3, 2)
    single = engine(data, capture_sites=frame([road], surface_area=[2.0]))
    double = engine(data, capture_sites=frame([road, road], surface_area=[2.0, 2.0]))
    np.testing.assert_array_equal(
        single.simulate(100, footprint_m3=[100]), double.simulate(100, footprint_m3=[100, 100]),
    )
    assert single.last_captured_volume_m3 == double.last_captured_volume_m3


def test_capacity_is_split_across_watersheds_and_unmapped_area_not_reassigned():
    model = engine(
        road_landscape(classes=np.full((3, 7), 3, dtype=np.uint16)),
        capture_sites=frame([cells(1, 1, 6, 2)], surface_area=[10.0]),
    )
    assert len(set(model.capture_sites.elements.leaf_ids)) > 1
    assert model.capture_sites.capacity_weights.sum() <= 0.5
    model.simulate(1000, footprint_m3=[0.1])
    assert model.last_captured_volume_m3 == pytest.approx(0.1 * model.capture_sites.capacity_weights.sum())


def test_no_footprint_capture_of_incoming_spill_when_its_road_generates_no_runoff():
    classes = np.ones((3, 7), dtype=np.uint16)
    classes[1, 5] = 257
    model = engine(road_landscape(classes), capture_sites=frame([cells(5, 1, 6, 2)], surface_area=[1.0]))
    model._runoff_model = replace(model._runoff_model, sewered_street_curve_number=1)
    baseline = model.simulate(2000)
    assert baseline[1, 5] > 0
    np.testing.assert_allclose(model.simulate(2000, footprint_m3=[1000]), baseline, rtol=1e-6)
    assert model.last_captured_volume_m3 == 0


@pytest.mark.parametrize("capacities", [[-1], [float("nan")], [float("inf")], [], [[1]]])
def test_invalid_capacities_preserve_last_successful_event(capacities):
    model = engine(road_landscape(), capture_sites=frame([cells(1, 1, 3, 2)], surface_area=[2.0]))
    model.simulate(52, footprint_m3=[0.01])
    previous = model.last_simulation, model.last_captured_volume_m3, model.last_generated_volume_m3
    for keyword in ("footprint_m3", "flow_through_m3"):
        with pytest.raises(ValueError):
            model.simulate(100, **{keyword: capacities})
    assert (model.last_simulation, model.last_captured_volume_m3, model.last_generated_volume_m3) == previous


def test_capacities_without_sites_fail():
    model = engine(road_landscape())
    with pytest.raises(ValueError, match="capture_sites"):
        model.simulate(52, footprint_m3=[1.0])
