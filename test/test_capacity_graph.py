import math
import unittest
from dataclasses import replace

import numpy as np

from aquagraph.rendering import render_depths
from aquagraph.routing import WaterSimulation
from aquagraph.terrain import build_depression_map
from aquagraph.terrain.capacity import build_capacity_graph


def two_pool_map():
    return build_depression_map(
        [[5] * 5, [5, 0, 2, 1, 5], [5] * 5],
        minimum_volume_m3=0.5, pixel_area_m2=1,
    )


def hillside_map():
    row = [2, 0, 1, 2, 4, 3.5, 4, 5, 4.5, 5, 6, 5.5, 6, 7, 6.5, 7, 9]
    elevation = np.full((3, len(row)), 9.0)
    elevation[1] = row
    return build_depression_map(elevation, minimum_volume_m3=1, pixel_area_m2=1)


class CapacityGraphTests(unittest.TestCase):
    def test_hidden_storage_counts_hillside_ponds_without_nested_or_pool_overlap(self):
        cases = (
            ([2, 0, 1, 2, 4, 3.5, 4, 6, 9], 1, 0.5),
            ([2, 0, 0, 1, 2, 4, 3.5, 3.75, 3.5, 4, 9], 2, 1.25),
            ([2, 0, 1, 2.25, 1.75, 2.25, 9], 1, 0.25),
            ([5, 0, 2, 1.5, 3, 5], 1, 0),
            ([5, 0, 3, 1, 4, 3.5, 4, 5], 1, 0),
            ([5, 0, 3, 1, 6, 5.5, 6, 9], 1, 0.5),
        )
        for row, threshold, expected in cases:
            with self.subTest(row=row):
                elevation = np.full((3, len(row)), 9.0)
                elevation[1] = row
                result = build_depression_map(
                    elevation, minimum_volume_m3=threshold, pixel_area_m2=1,
                )
                self.assertEqual(
                    sum(w.hidden_storage_capacity_m3 for w in result.watersheds), expected,
                )
                graph = result.capacity_graph
                self.assertEqual(
                    sum(n.hidden_storage_capacity_m3 for n in graph.nodes if n.parent_id == 0),
                    expected,
                )
                for watershed in result.watersheds:
                    self.assertEqual(
                        watershed.hidden_storage_capacity_m3,
                        graph.node(watershed.watershed_id).hidden_storage_capacity_m3,
                    )

    def test_binary_parent_has_exact_merge_spill_and_storage_endpoints(self):
        depression_map = two_pool_map()
        graph = depression_map.capacity_graph
        self.assertIs(graph.leaf_labels, depression_map.catchment_labels)
        self.assertEqual(graph.leaf_count, 2)
        self.assertEqual(len(graph.nodes), 3)
        left, right, parent = graph.nodes
        self.assertEqual((left.parent_id, right.parent_id), (3, 3))
        self.assertEqual(parent.children, (1, 2))
        self.assertEqual(parent.parent_id, 0)
        self.assertEqual(parent.minimum_level_m, 2)
        self.assertEqual(parent.spill_level_m, 5)
        self.assertEqual(parent.minimum_volume_m3, left.capacity_m3 + right.capacity_m3)
        self.assertEqual(parent.minimum_volume_m3, 3)
        self.assertEqual(parent.capacity_m3, 12)
        curve = graph.storage_curve(parent.node_id)
        np.testing.assert_array_equal(curve.volume_m3, [3, 12])
        np.testing.assert_array_equal(curve.level_m, [2, 5])
        self.assertEqual(curve.level_for_volume(6), 3)
        for node in graph.nodes:
            edge = graph.connections[node.spill_connection_id]
            self.assertEqual(edge.elevation_m, node.spill_level_m)
            self.assertEqual(
                {edge.leaf_a, edge.leaf_b},
                {node.spill_source_leaf_id, node.spill_target_leaf_id},
            )

    def test_curve_error_is_at_most_one_centimetre_between_all_exact_knots(self):
        elevation = np.full((3, 1003), 10.0)
        ground = np.linspace(0, 9.99, 1001)
        elevation[1, 1:-1] = ground
        labels = np.zeros(elevation.shape, dtype=np.uint16)
        labels[1, 1:-1] = 1
        graph = build_capacity_graph(elevation, labels, pixel_area_m2=0.16)
        curve = graph.storage_curve(1)
        exact_levels = np.append(ground, 10.0)
        counts = np.searchsorted(ground, exact_levels, side="left")
        sums = np.concatenate(([0.0], np.cumsum(ground)))
        exact_volumes = (exact_levels * counts - sums[counts]) * 0.16
        queries = np.unique(np.concatenate((
            exact_volumes, np.linspace(0, exact_volumes[-1], 100001),
        )))
        exact = np.interp(queries, exact_volumes, exact_levels)
        approximate = np.interp(queries, curve.volume_m3, curve.level_m)
        maximum_error = float(np.max(np.abs(exact - approximate)))
        self.assertLessEqual(maximum_error, 0.01)
        self.assertAlmostEqual(graph.node(1).curve_error_m, maximum_error, places=12)
        self.assertGreater(curve.volume_m3.size, 2)
        self.assertLess(curve.volume_m3.size, exact_levels.size)
        self.assertEqual(curve.level_m[0], 0)
        self.assertEqual(curve.level_m[-1], 10)
        self.assertAlmostEqual(curve.volume_m3[-1], math.fsum(10 - ground) * 0.16)

    def test_tied_saddles_form_binary_zero_range_parent(self):
        result = build_depression_map(
            [[5] * 7, [5, 0, 2, 0, 2, 0, 5], [5] * 7],
            minimum_volume_m3=0.5, pixel_area_m2=1,
        )
        graph = result.capacity_graph
        self.assertEqual(graph.leaf_count, 3)
        parents = [node for node in graph.nodes if node.children is not None]
        self.assertEqual(len(parents), 2)
        zero_range = [node for node in parents if node.minimum_level_m == node.spill_level_m]
        self.assertEqual(len(zero_range), 1)
        curve = graph.storage_curve(zero_range[0].node_id)
        self.assertEqual(curve.volume_m3.size, 1)
        self.assertEqual(curve.level_for_volume(float(curve.volume_m3[0])), 2)

    def test_complex_curves_can_require_more_than_one_hundred_samples(self):
        elevation = np.full((3, 1003), 1000.0)
        elevation[1, 1:-1] = np.linspace(0, 999, 1001)
        labels = np.zeros(elevation.shape, dtype=np.uint16)
        labels[1, 1:-1] = 1
        graph = build_capacity_graph(elevation, labels, pixel_area_m2=1)
        self.assertGreater(graph.storage_curve(1).volume_m3.size, 100)
        self.assertLessEqual(graph.node(1).curve_error_m, 0.01)

    def test_curve_rejects_out_of_range_queries(self):
        graph = two_pool_map().capacity_graph
        for value in (-1, 100, np.nan, np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                graph.storage_curve(1).level_for_volume(value)
        for node_id in (0, -1, 99):
            with self.subTest(node_id=node_id), self.assertRaises(ValueError):
                graph.storage_curve(node_id)


class WaterSimulationTests(unittest.TestCase):
    def test_four_small_ponds_fill_before_visible_storage_and_preserve_mass(self):
        result = hillside_map()
        graph = result.capacity_graph
        self.assertEqual(graph.nodes[0].hidden_storage_capacity_m3, 2)
        self.assertEqual(graph.nodes[0].capacity_m3, 3)
        simulation = WaterSimulation(graph)
        first = simulation.add_water({1: 1.5})
        self.assertEqual(first.hidden_retained_volume_m3, 1.5)
        self.assertEqual(first.nodes[0].stored_volume_m3, 0)
        np.testing.assert_array_equal(render_depths(first), 0)
        with self.assertRaises(ValueError):
            simulation.add_water({1: 0.5, 0: 1})
        self.assertEqual(simulation.snapshot().hidden_retained_volume_m3, 1.5)
        filled = simulation.add_water({1: 0.5})
        np.testing.assert_array_equal(render_depths(filled), 0)
        visible = simulation.add_water({1: 1})
        self.assertEqual(visible.hidden_retained_volume_m3, 2)
        self.assertEqual(float(render_depths(visible).sum()), 1)
        full = simulation.add_water({1: 10})
        self.assertEqual(full.retained_volume_m3, 5)
        self.assertEqual(full.hidden_retained_volume_m3, 2)
        self.assertEqual(full.exterior_outflow_m3, 8)
        self.assertEqual(full.cumulative_added_volume_m3, 13)
        self.assertEqual(float(render_depths(full).sum()), 3)
        self.assertEqual(first.hidden_retained_volume_m3, 1.5)
        self.assertEqual(WaterSimulation(graph).snapshot().hidden_retained_volume_m3, 0)

    def test_spill_bypasses_hillside_storage_and_hidden_water_survives_pool_merges(self):
        graph = two_pool_map().capacity_graph
        left, right, parent = graph.nodes
        graph = replace(graph, nodes=(
            left, replace(right, hidden_storage_capacity_m3=0.5),
            replace(parent, hidden_storage_capacity_m3=0.5),
        ))
        simulation = WaterSimulation(graph)
        spilled = simulation.add_water({1: 2.5})
        self.assertEqual(spilled.nodes[1].stored_volume_m3, 0.5)
        self.assertEqual(spilled.hidden_retained_volume_m3, 0)
        simulation.add_water({2: 0.25})
        merged = simulation.add_water({1: 0.5})
        self.assertTrue(merged.nodes[2].active)
        self.assertEqual(merged.nodes[2].stored_volume_m3, 3)
        self.assertEqual(merged.nodes[2].hidden_retained_volume_m3, 0.25)
        self.assertEqual(merged.retained_volume_m3, 3.25)
        updated = simulation.add_water({2: 0.5})
        self.assertEqual(updated.hidden_retained_volume_m3, 0.5)
        self.assertEqual(updated.nodes[2].stored_volume_m3, 3.25)
        self.assertAlmostEqual(
            sum(n.stored_volume_m3 + n.hidden_retained_volume_m3 for n in updated.nodes if n.active),
            updated.retained_volume_m3,
        )

    def test_overflow_fills_neighbor_before_merging(self):
        simulation = WaterSimulation(two_pool_map().capacity_graph)
        result = simulation.add_water({1: 2.5})
        left, right, parent = result.nodes
        self.assertTrue(left.active)
        self.assertTrue(right.active)
        self.assertFalse(parent.active)
        self.assertEqual(left.water_level_m, 2)
        self.assertEqual(right.water_level_m, 1.5)
        self.assertEqual((left.stored_volume_m3, right.stored_volume_m3), (2, 0.5))
        self.assertEqual(left.spillover_m3, 0.5)
        self.assertEqual(result.retained_volume_m3, 2.5)
        self.assertEqual(result.exterior_outflow_m3, 0)

    def test_merge_and_additions_to_children_of_an_active_parent(self):
        simulation = WaterSimulation(two_pool_map().capacity_graph)
        merged = simulation.add_water({1: 3})
        self.assertEqual([node.node_id for node in merged.nodes if node.active], [3])
        self.assertEqual(merged.nodes[2].water_level_m, 2)
        result = simulation.add_water({2: 3})
        self.assertEqual(result.nodes[2].water_level_m, 3)
        self.assertEqual(result.nodes[2].stored_volume_m3, 6)
        self.assertEqual(result.retained_volume_m3, 6)
        self.assertEqual(sum(node.stored_volume_m3 for node in result.nodes if node.active), 6)
        self.assertEqual(result.nodes[1].spillover_m3, 0)
        # A previous result is a snapshot, not mutable simulation state.
        self.assertEqual(merged.retained_volume_m3, 3)

    def test_root_overflow_is_permanent_and_mass_is_not_double_counted(self):
        simulation = WaterSimulation(two_pool_map().capacity_graph)
        first = simulation.add_water({1: 16})
        self.assertEqual(first.retained_volume_m3, 12)
        self.assertEqual(first.exterior_outflow_m3, 4)
        self.assertEqual(first.nodes[2].spillover_m3, 4)
        second = simulation.add_water({2: 2})
        self.assertEqual(second.retained_volume_m3, 12)
        self.assertEqual(second.exterior_outflow_m3, 2)
        self.assertEqual(second.cumulative_exterior_outflow_m3, 6)
        self.assertEqual(second.cumulative_added_volume_m3, 18)
        self.assertEqual(second.nodes[2].water_level_m, 5)

    def test_saturated_decimal_pool_uses_its_exact_storage_curve_endpoint(self):
        area = 0.9973662248101309
        saddle = 1.296954940572705
        boundary = 4.605050109098916
        graph = build_depression_map(
            [[boundary] * 5, [boundary, 0, saddle, 1, boundary], [boundary] * 5],
            minimum_volume_m3=0.00001, pixel_area_m2=area,
        ).capacity_graph
        simulation = WaterSimulation(graph)
        result = simulation.add_water({1: 1000})
        self.assertEqual(result.nodes[2].water_level_m, boundary)
        self.assertAlmostEqual(result.retained_volume_m3, graph.nodes[2].capacity_m3)
        self.assertAlmostEqual(result.retained_volume_m3 + result.exterior_outflow_m3, 1000)
        self.assertTrue(np.isfinite(simulation.render_depths()).all())
        second = simulation.add_water({2: 1})
        self.assertEqual(second.nodes[2].water_level_m, boundary)
        self.assertEqual(second.exterior_outflow_m3, 1)

    def test_nested_merges_and_equal_saddles_terminate(self):
        result = build_depression_map(
            [[5] * 7, [5, 0, 2, 0, 2, 0, 5], [5] * 7],
            minimum_volume_m3=0.5, pixel_area_m2=1,
        )
        simulation = WaterSimulation(result.capacity_graph)
        state = simulation.add_water({1: 7})
        active = [node for node in state.nodes if node.active]
        self.assertEqual(len(active), 1)
        self.assertAlmostEqual(active[0].water_level_m, 2.2)
        self.assertEqual(state.retained_volume_m3, 7)
        full = simulation.add_water({3: 100})
        self.assertEqual(full.retained_volume_m3, 21)
        self.assertEqual(full.cumulative_exterior_outflow_m3, 86)

    def test_spills_can_pass_through_a_lower_exterior_draining_pool(self):
        elevation = np.full((5, 7), 9.0)
        elevation[2, 1:] = [0, 2, 1, 3, 0, 1]
        result = build_depression_map(elevation, minimum_volume_m3=0.5, pixel_area_m2=1)
        simulation = WaterSimulation(result.capacity_graph)
        state = simulation.add_water({1: 100})
        self.assertEqual(state.retained_volume_m3, 7)
        self.assertEqual(state.exterior_outflow_m3, 93)
        self.assertEqual(len([node for node in state.nodes if node.active]), 2)
        # Multiple node transfers are not separate losses from the domain.
        self.assertGreater(sum(node.spillover_m3 for node in state.nodes), state.exterior_outflow_m3)

    def test_nested_parents_activate_only_at_their_respective_saddles(self):
        result = build_depression_map(
            [[5] * 7, [5, 0, 2, 1, 3, 0, 5], [5] * 7],
            minimum_volume_m3=0.5, pixel_area_m2=1,
        )
        simulation = WaterSimulation(result.capacity_graph)
        partial = simulation.add_water({1: 8})
        active = [node for node in partial.nodes if node.active]
        self.assertEqual({node.node_id for node in active}, {3, 4})
        self.assertEqual([node.stored_volume_m3 for node in active], [2, 6])
        merged = simulation.add_water({3: 1})
        self.assertEqual([node.node_id for node in merged.nodes if node.active], [5])
        self.assertEqual(merged.nodes[4].water_level_m, 3)
        self.assertEqual(merged.nodes[4].stored_volume_m3, 9)
        full = simulation.add_water({2: 12})
        self.assertEqual(full.retained_volume_m3, 19)
        self.assertEqual(full.exterior_outflow_m3, 2)

    def test_invalid_batch_is_rejected_without_partial_addition(self):
        simulation = WaterSimulation(two_pool_map().capacity_graph)
        for additions in ({1: 1, 0: 2}, {3: 1}, {1: -1}, {1: np.nan}, {1: np.inf}, {True: 1}):
            with self.subTest(additions=additions), self.assertRaises(ValueError):
                simulation.add_water(additions)
            self.assertEqual(simulation.snapshot().retained_volume_m3, 0)
            self.assertEqual(simulation.snapshot().cumulative_added_volume_m3, 0)

    def test_depth_raster_is_rendered_only_when_requested(self):
        result = two_pool_map()
        simulation = WaterSimulation(result.capacity_graph)
        dry = simulation.render_depths()
        np.testing.assert_array_equal(dry, 0)
        simulation.add_water({1: 6})
        depth = simulation.render_depths()
        self.assertEqual(depth.dtype, np.float32)
        np.testing.assert_array_equal(depth[1], [0, 3, 1, 2, 0])
        self.assertEqual(float(depth.sum()), 6)
        self.assertFalse(hasattr(simulation, "depth"))

    def test_empty_graph_and_nodata_rendering(self):
        elevation = np.ones((3, 3))
        elevation[1, 1] = np.nan
        graph = build_depression_map(
            elevation, minimum_volume_m3=1, pixel_area_m2=1,
        ).capacity_graph
        simulation = WaterSimulation(graph)
        self.assertEqual(simulation.add_water({}).nodes, ())
        depth = simulation.render_depths()
        self.assertTrue(np.isnan(depth[1, 1]))
        self.assertEqual(depth[0, 0], 0)
        with self.assertRaises(ValueError):
            simulation.add_water({1: 1})

    def test_independent_states_share_graph_and_not_stored_water(self):
        graph = two_pool_map().capacity_graph
        first, second = WaterSimulation(graph), WaterSimulation(graph)
        first.add_water({1: 1})
        self.assertEqual(second.snapshot().retained_volume_m3, 0)
        self.assertIs(first.capacity_graph, second.capacity_graph)

    def test_saved_result_renders_independently_of_later_pool_merges(self):
        elevation = np.array([[5] * 5, [5, 0, 2, 1, 5], [5] * 5], dtype=float)
        elevation[0, 0] = np.nan
        graph = build_depression_map(
            elevation, minimum_volume_m3=0.5, pixel_area_m2=1,
        ).capacity_graph
        simulation = WaterSimulation(graph)
        partial = simulation.add_water({1: 2.5})
        original_depth = render_depths(partial)
        np.testing.assert_array_equal(original_depth[1], [0, 2, 0, 0.5, 0])
        self.assertTrue(np.isnan(original_depth[0, 0]))
        full = simulation.add_water({2: 100})
        np.testing.assert_array_equal(render_depths(full)[1], [0, 5, 3, 4, 0])
        del simulation
        np.testing.assert_array_equal(render_depths(partial), original_depth)


if __name__ == "__main__":
    unittest.main()
