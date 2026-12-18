"""The compiled replay (aquagraph.replay) against WaterSimulation, float for float, on random terrains.

Terrains are smoothed, coarsely quantized noise, so pools merge, spill in chains and tie; some have NaN holes.
Each case adds water in one to three batches to random subsets of leaves, from tiny volumes to floods.
"""

import math

import numpy as np
import pytest

from aquagraph.rendering import leaf_water_levels
from aquagraph.replay import PackedGraph, ReplayState, add_water, pool_levels
from aquagraph.routing import WaterSimulation
from aquagraph.terrain import build_depression_map

CASES = 200
SEED = 20261218


def random_graph(rng):
    rows, cols = (int(n) for n in rng.integers(4, 50, size=2))
    elevation = rng.normal(size=(rows, cols))
    for _ in range(int(rng.integers(0, 4))):
        elevation = (elevation + np.roll(elevation, 1, 0) + np.roll(elevation, 1, 1)) / 3
    elevation = (elevation * rng.choice([1.0, 5.0, 20.0])).round(int(rng.integers(0, 3)))
    if rng.random() < 0.3:
        elevation[rng.random(elevation.shape) < 0.05] = np.nan
    try:
        return build_depression_map(
            elevation, minimum_volume_m3=float(rng.choice([0.01, 0.1, 1.0])), pixel_area_m2=0.16,
        ).capacity_graph
    except (ValueError, RuntimeError):
        return None


def random_batch(rng, graph):
    volumes = np.zeros(graph.leaf_count + 1)
    chosen = rng.random(graph.leaf_count) < rng.choice([0.2, 0.7, 1.0])
    scale = float(rng.choice([1e-3, 0.1, 1.0, 10.0, 1000.0]))
    volumes[1:][chosen] = rng.exponential(scale, size=int(chosen.sum()))
    return volumes


def stored_volumes(graph, incremental):
    """NodeWaterState.stored_volume_m3 from incremental volumes, summed as WaterSimulation's snapshot does."""
    volumes = incremental[1:].copy()
    for node in graph.nodes:
        if node.children is not None:
            volumes[node.node_id - 1] += sum(volumes[child - 1] for child in node.children)
    return volumes


def assert_state_matches(graph, packed, state, exterior, expected):
    assert exterior == expected.exterior_outflow_m3
    np.testing.assert_array_equal(state.active[1:], [node.active for node in expected.nodes])
    np.testing.assert_array_equal(state.spillover_m3[1:], [node.spillover_m3 for node in expected.nodes])
    np.testing.assert_array_equal(
        stored_volumes(graph, state.incremental_m3), [node.stored_volume_m3 for node in expected.nodes],
    )
    assert math.fsum(state.incremental_m3) == expected.retained_volume_m3
    leaves = np.arange(1, graph.leaf_count + 1)
    np.testing.assert_array_equal(pool_levels(packed, state, leaves), leaf_water_levels(expected)[1:])


@pytest.fixture(scope="module")
def cases():
    rng = np.random.default_rng(SEED)
    graphs = []
    while len(graphs) < CASES:
        graph = random_graph(rng)
        if graph is not None and graph.leaf_count:
            graphs.append((graph, [random_batch(rng, graph) for _ in range(int(rng.integers(1, 4)))]))
    return graphs


def test_cases_merge_and_spill(cases):
    merging = sum(any(node.children for node in graph.nodes) for graph, _ in cases)
    assert merging > CASES // 2, "Too few graphs have merge parents to be informative."


def test_replay_matches_water_simulation_batch_by_batch(cases):
    for index, (graph, batches) in enumerate(cases):
        packed = PackedGraph.of(graph)
        state = ReplayState.dry(packed)
        simulation = WaterSimulation(graph)
        for batch in batches:
            expected = simulation.add_water({leaf: batch[leaf] for leaf in range(1, graph.leaf_count + 1)})
            exterior, captured = add_water(packed, state, batch)
            assert captured == 0
            try:
                assert_state_matches(graph, packed, state, exterior, expected)
            except AssertionError as error:
                raise AssertionError(f"case {index}") from error


def test_dry_state_levels_are_the_pool_floors(cases):
    graph, _ = cases[0]
    packed = PackedGraph.of(graph)
    leaves = np.arange(1, graph.leaf_count + 1)
    np.testing.assert_array_equal(
        pool_levels(packed, ReplayState.dry(packed), leaves),
        leaf_water_levels(WaterSimulation(graph).snapshot())[1:],
    )


@pytest.mark.parametrize("volumes", [
    [0, -1.0, 0], [0, np.nan, 0], [0, np.inf, 0], [1.0], [0, 1.0, 2.0, 3.0], [0, 1e308, 1e308],
])
def test_invalid_input_is_rejected_before_changing_state(volumes):
    graph = build_depression_map(
        [[5] * 6, [5, 0, 2, 3, 0, 5], [5] * 6], minimum_volume_m3=0.5, pixel_area_m2=1,
    ).capacity_graph
    assert graph.leaf_count == 2
    packed = PackedGraph.of(graph)
    state = ReplayState.dry(packed)
    add_water(packed, state, np.r_[0, np.ones(graph.leaf_count)])
    before = state.incremental_m3.copy()
    with pytest.raises(ValueError):
        add_water(packed, state, volumes)
    np.testing.assert_array_equal(state.incremental_m3, before)
    with pytest.raises(ValueError):
        state.reset(packed, [-1.0])
    np.testing.assert_array_equal(state.incremental_m3, before)
    for leaves in ([0], [graph.leaf_count + 1]):
        with pytest.raises(ValueError):
            pool_levels(packed, state, leaves)


def test_replay_with_capture_elements_matches_the_reference():
    """Random landscapes and sites (test_capture.random_landscape), random capacities, two batches each."""
    from test_capture import engine, random_landscape

    rng = np.random.default_rng(SEED + 1)
    checked = 0
    while checked < 60:
        case = random_landscape(rng)
        if case is None:
            continue
        model = engine(case[0], capture_sites=case[1])
        sites, graph = model.capture_sites, model.capacity_graph
        if not sites.elements.leaf_ids.size:
            continue
        rainfall = float(rng.choice([20, 100, 1000]))
        footprint = rng.exponential(2, sites.site_count)
        direct, entering, _ = sites.inflows(sites.runoff(model._class_depths_m(rainfall)), footprint)
        capacities = rng.exponential(5, sites.site_count)[sites.element_sites] * sites.capacity_weights
        simulation = WaterSimulation(graph, sites.elements, capacities)
        packed = PackedGraph.of(graph, sites.elements)
        state = ReplayState.dry(packed, capacities)
        share = rng.random()
        for leaf_volumes, element_volumes in ((direct * share, entering * share), (direct * (1 - share), entering)):
            expected = simulation.add_water(
                {leaf: leaf_volumes[leaf] for leaf in range(1, graph.leaf_count + 1)}, element_volumes,
            )
            exterior, captured = add_water(packed, state, leaf_volumes, element_volumes)
            assert captured == expected.captured_volume_m3, f"case {checked}"
            np.testing.assert_array_equal(capacities - state.remaining_m3, simulation.element_captured_m3)
            assert_state_matches(graph, packed, state, exterior, expected)
        checked += 1
