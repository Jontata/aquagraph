from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import LineString, Point

from aquagraph import Aquagraph, InterventionConfigError
from aquagraph.interventions import PondInterventions
from aquagraph.rendering import leaf_water_levels
from aquagraph.replay import PackedGraph, ReplayState, add_water, pond_levels
from aquagraph.routing import WaterSimulation
from aquagraph.terrain import build_depression_map
from test_capture import CORRIDOR, TRANSFORM, cells, engine, frame, prepared


def independent_graph():
    graph = build_depression_map(
        [[5] * 7, [5, 0, 2, 1, 3, 0, 5], [5] * 7],
        minimum_volume_m3=0.1, pixel_area_m2=1,
    ).capacity_graph
    return replace(
        graph,
        nodes=tuple(
            replace(
                node, parent_id=0, children=None, minimum_level_m=0, spill_level_m=10,
                minimum_volume_m3=0, capacity_m3=10, spill_target_leaf_id=0,
            ) for node in graph.nodes[:3]
        ),
        curve_offsets=np.array([0, 2, 4, 6], np.int64),
        curve_volume_m3=np.tile([0.0, 10.0], 3),
        curve_level_m=np.tile([0.0, 10.0], 3),
    )


def interventions(graph, storage=(), transfers=()):
    sources = np.array([source for source, _ in transfers], np.int64)
    targets = np.array([target for _, target in transfers], np.int64)
    order = np.lexsort((np.arange(len(transfers)), targets, sources)).astype(np.int64)
    offsets = np.searchsorted(sources[order], np.arange(graph.leaf_count + 2)).astype(np.int64)
    return PondInterventions(
        graph.leaf_count, np.array(storage, np.int64), offsets, targets[order], order,
    )


def route(graph, layout, batches, storage=None, transfers=None):
    reference = WaterSimulation(
        graph, pond_interventions=layout, storage_m3=storage, transfer_m3=transfers,
    )
    packed = PackedGraph.of(graph, pond_interventions=layout)
    state = ReplayState.dry(packed, storage_m3=storage, transfer_m3=transfers)
    outflow_total = 0.0
    for batch in batches:
        expected = reference.add_water(batch)
        volumes = np.zeros(graph.leaf_count + 1)
        for leaf, volume in batch.items():
            volumes[leaf] = volume
        outflow, captured = add_water(packed, state, volumes)
        outflow_total += outflow
        assert captured == 0
        assert state.stored_m3 == expected.cumulative_stored_volume_m3
        assert outflow_total == expected.cumulative_outflow_m3
        np.testing.assert_array_equal(
            pond_levels(packed, state, np.arange(1, graph.leaf_count + 1)),
            leaf_water_levels(expected)[1:],
        )
    return expected, state


def test_transfers_share_water_proportionally_and_take_priority_over_storage():
    graph = independent_graph()
    layout = interventions(graph, storage=[1], transfers=[(1, 2), (1, 3)])
    result, state = route(graph, layout, [{1: 2}], storage=[100], transfers=[3, 1])
    np.testing.assert_array_equal(leaf_water_levels(result)[1:], [0, 1.5, 0.5])
    np.testing.assert_array_equal(state.transfer_remaining_m3, [1.5, 0.5])
    assert result.stored_volume_m3 == 0
    result, state = route(graph, layout, [{1: 2}, {1: 4}], storage=[1], transfers=[3, 1])
    np.testing.assert_array_equal(leaf_water_levels(result)[1:], [1, 3, 1])
    np.testing.assert_array_equal(state.transfer_remaining_m3, [0, 0])
    assert result.cumulative_stored_volume_m3 == 1


def test_hidden_storage_keeps_the_surface_dry_until_its_budget_is_filled():
    graph = independent_graph()
    layout = interventions(graph, storage=[1])
    below, _ = route(graph, layout, [{1: 1}], storage=[2])
    assert below.stored_volume_m3 == 1
    np.testing.assert_array_equal(leaf_water_levels(below)[1:], [0, 0, 0])
    above, _ = route(graph, layout, [{1: 1}, {1: 1}, {1: 1}], storage=[2])
    assert above.cumulative_stored_volume_m3 == 2
    np.testing.assert_array_equal(leaf_water_levels(above)[1:], [1, 0, 0])


def test_exhausted_transfer_uses_original_storage_and_height_based_spill():
    graph = independent_graph()
    result, _ = route(graph, interventions(graph, transfers=[(1, 2)]), [{1: 18}], transfers=[3])
    np.testing.assert_array_equal(leaf_water_levels(result)[1:], [10, 3, 0])
    assert result.outflow_m3 == 5


def test_chained_connections_have_independent_budgets_and_conserve_water():
    graph = independent_graph()
    layout = interventions(graph, transfers=[(1, 2), (2, 0)])
    result, state = route(graph, layout, [{1: 8}], transfers=[3, 2])
    np.testing.assert_array_equal(leaf_water_levels(result)[1:], [5, 1, 0])
    np.testing.assert_array_equal(state.transfer_remaining_m3, [0, 0])
    assert result.ponded_volume_m3 + result.outflow_m3 == 8
    assert result.outflow_m3 == 2


def test_storage_budget_is_shared_by_later_natural_spills_and_survives_merging():
    graph = build_depression_map(
        [[5] * 5, [5, 0, 2, 1, 5], [5] * 5],
        minimum_volume_m3=0.1, pixel_area_m2=1,
    ).capacity_graph
    layout = interventions(graph, storage=[2, 2])
    result, _ = route(graph, layout, [{1: 2.5}, {1: 0.5}], storage=[0.4, 0.6])
    np.testing.assert_array_equal(leaf_water_levels(result)[1:], [2, 1])
    assert result.cumulative_stored_volume_m3 == 1
    result, _ = route(graph, layout, [{1: 9}], storage=[0.4, 0.6])
    assert result.nodes[2].active
    assert result.ponded_volume_m3 == 8
    assert result.stored_volume_m3 == 1


@pytest.mark.parametrize("kind", ["storage", "transfer"])
def test_sources_without_a_retained_depression_raise_configuration_error(kind):
    point = Point(TRANSFORM * (0.5, 0.5))
    kwargs = (
        {"storage_sites": frame([point])}
        if kind == "storage" else
        {"transfer_sites": frame([LineString([point, Point(TRANSFORM * (1.5, 1.5))])])}
    )
    with pytest.raises(InterventionConfigError, match="configuration.*retained depression"):
        engine(prepared(CORRIDOR), **kwargs)


@pytest.mark.parametrize("site", [
    Point(0, 0),
    LineString([TRANSFORM * (1.5, 1.5), TRANSFORM * (2.5, 1.5)]),
])
def test_invalid_storage_geometry_is_a_configuration_error(site):
    with pytest.raises(InterventionConfigError):
        engine(prepared(CORRIDOR), storage_sites=frame([site]))


def test_connections_are_independent_of_configuration_array_order():
    graph = independent_graph()
    first, _ = route(
        graph, interventions(graph, transfers=[(1, 2), (1, 3)]), [{1: 2}], transfers=[3, 1],
    )
    second, _ = route(
        graph, interventions(graph, transfers=[(1, 3), (1, 2)]), [{1: 2}], transfers=[1, 3],
    )
    np.testing.assert_array_equal(leaf_water_levels(first), leaf_water_levels(second))


def test_registered_interventions_match_replay_reset_each_event_and_survive_save_load(tmp_path):
    points = frame([Point(TRANSFORM * (col + 0.5, 1.5)) for col in range(1, 10)])
    model = engine(
        prepared(CORRIDOR), observations=points, retain_raster=False,
        capture_sites=frame([cells(6, 1, 7, 2)]),
        storage_sites=frame([Point(TRANSFORM * (9.5, 1.5))]),
        transfer_sites=frame([LineString([
            TRANSFORM * (1.5, 1.5), TRANSFORM * (0.5, 0.5),
        ])]),
    )
    baseline = model.evaluate(10000, flow_through_m3=[0]).depths_m.copy()
    for rain in (0, 52, 10000, 52):
        kwargs = dict(flow_through_m3=[1], storage_m3=[3], transfer_m3=[4])
        depths = model.simulate(rain, **kwargs)
        result = model.evaluate(rain, **kwargs)
        np.testing.assert_array_equal(result.depths_m, depths)
        assert result.stored_m3 == model.last_stored_volume_m3
        assert result.generated_m3 == pytest.approx(
            result.captured_m3 + result.stored_m3 + result.ponded_m3 + result.outflow_m3,
        )
    model.save(tmp_path / "ponds.pkl")
    loaded = Aquagraph.load(tmp_path / "ponds.pkl")
    np.testing.assert_array_equal(
        loaded.evaluate(10000, flow_through_m3=[0], storage_m3=[0], transfer_m3=[0]).depths_m, baseline,
    )
    np.testing.assert_array_equal(
        loaded.evaluate(10000, **kwargs).depths_m, model.evaluate(10000, **kwargs).depths_m,
    )
    with pytest.raises(ValueError, match="storage_m3"):
        model.evaluate(52, storage_m3=[-1])
    with pytest.raises(ValueError, match="transfer_m3"):
        model.simulate(52, transfer_m3=[np.inf])
