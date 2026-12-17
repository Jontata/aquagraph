import unittest
from unittest.mock import patch

import numpy as np

from aquagraph.terrain import build_depression_map
from aquagraph.terrain.depressions import _compact_labels
from aquagraph.terrain.hierarchy import (
    build_depression_hierarchy,
    find_spill_edges,
    map_volume_depressions,
)


class BuildDepressionMapTests(unittest.TestCase):
    def test_compact_labels_preserve_ids_at_uint16_boundary(self) -> None:
        for maximum, dtype in ((65535, np.uint16), (65536, np.uint32)):
            with self.subTest(maximum=maximum):
                labels = np.array([[0, 1, 65535, maximum]], dtype=np.int64)
                compact = _compact_labels(labels)
                self.assertEqual(compact.dtype, dtype)
                np.testing.assert_array_equal(compact, labels)
                self.assertLess(compact.nbytes, labels.nbytes)
        for invalid in (-1, 2**32):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _compact_labels(np.array([[0, invalid]], dtype=np.int64))

    def test_stored_grids_are_compact_without_rounding_storage_volumes(self) -> None:
        elevation = np.ma.array(np.ones((5, 5)), mask=False)
        elevation[2, 2] = 0.123456789
        elevation.mask[1, 1] = True
        result = build_depression_map(elevation, minimum_volume_m3=0.1, pixel_area_m2=0.25)
        self.assertEqual(result.catchment_labels.dtype, np.uint16)
        self.assertEqual(result.depression_labels.dtype, np.uint16)
        self.assertEqual(result.depth_at_spill_m.dtype, np.float32)
        expected_depth = 1 - 0.123456789
        self.assertEqual(result.depth_at_spill_m[2, 2], np.float32(expected_depth))
        self.assertTrue(np.isnan(result.depth_at_spill_m[1, 1]))
        self.assertEqual(result.depth_at_spill_m[0, 0], 0)
        self.assertEqual(result.watersheds[0].storage_volume_m3, expected_depth * 0.25)
        grid_bytes = sum(array.nbytes for array in (
            result.catchment_labels, result.depression_labels, result.depth_at_spill_m,
        ))
        self.assertEqual(grid_bytes, elevation.size * 8)

    def test_returns_spatial_areas_and_outlet_for_each_watershed(self) -> None:
        elevation = np.full((5, 5), 9.0)
        elevation[2, 2:5] = [0, 2, 1]
        result = build_depression_map(elevation, minimum_volume_m3=0.5, pixel_area_m2=0.25)
        self.assertEqual(len(result.watersheds), 1)
        watershed = result.watersheds[0]
        self.assertEqual(watershed.watershed_id, 1)
        self.assertEqual(watershed.depression_area_m2, 0.25)
        self.assertEqual(watershed.catchment_area_m2, 0.5)
        self.assertEqual(watershed.storage_volume_m3, 0.5)
        self.assertEqual(watershed.floor_elevation_m, 0)
        self.assertEqual(watershed.spill_elevation_m, 2)
        self.assertEqual(watershed.bottom_point, (2, 2))
        self.assertEqual(watershed.spillover_point, (2, 3))
        self.assertEqual(watershed.spillover_target, (2, 4))
        self.assertEqual(watershed.downstream_watershed_id, 0)
        np.testing.assert_array_equal(np.argwhere(result.depression_labels == 1), [[2, 2]])
        np.testing.assert_array_equal(np.argwhere(result.catchment_labels == 1), [[2, 2], [2, 3]])

    def test_spill_targets_reference_other_watershed_records(self) -> None:
        elevation = [[5] * 5, [5, 0, 2, 1, 5], [5] * 5]
        result = build_depression_map(elevation, minimum_volume_m3=0.5, pixel_area_m2=0.5)
        self.assertEqual(len(result.watersheds), 2)
        first, second = result.watersheds
        self.assertEqual(first.downstream_watershed_id, second.watershed_id)
        self.assertEqual(second.downstream_watershed_id, first.watershed_id)
        for watershed in result.watersheds:
            self.assertEqual(
                result.catchment_labels[watershed.spillover_point], watershed.watershed_id,
            )
            self.assertEqual(
                result.catchment_labels[watershed.spillover_target],
                watershed.downstream_watershed_id,
            )
        self.assertEqual(first.storage_volume_m3, 1)
        self.assertEqual(second.storage_volume_m3, 0.5)

    def test_empty_result_distinguishes_nodata_from_exterior_drainage(self) -> None:
        elevation = np.ma.array(np.ones((3, 4)), mask=False)
        elevation.mask[1, 1] = True
        result = build_depression_map(elevation, minimum_volume_m3=0.1, pixel_area_m2=1)
        self.assertEqual(result.watersheds, ())
        np.testing.assert_array_equal(result.catchment_labels, 0)
        np.testing.assert_array_equal(result.depression_labels, 0)
        np.testing.assert_array_equal(result.valid_mask, ~elevation.mask)
        self.assertTrue(np.isnan(result.depth_at_spill_m[1, 1]))
        self.assertEqual(result.depth_at_spill_m[0, 0], 0)

    def test_keeps_results_in_memory_without_modifying_input(self) -> None:
        elevation = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.float64)
        original = elevation.copy()
        with (
            patch("builtins.open", side_effect=AssertionError("Unexpected file I/O")),
            patch("numpy.save", side_effect=AssertionError("Unexpected file I/O")),
            patch("numpy.savez", side_effect=AssertionError("Unexpected file I/O")),
            patch("numpy.savez_compressed", side_effect=AssertionError("Unexpected file I/O")),
        ):
            result = build_depression_map(elevation, minimum_volume_m3=0.5, pixel_area_m2=1)
        np.testing.assert_array_equal(elevation, original)
        self.assertEqual(result.watersheds[0].storage_volume_m3, 1)


class DepressionHierarchyTests(unittest.TestCase):
    def test_open_boundary_does_not_create_edge_or_flat_sinks(self) -> None:
        for elevation in (
            np.ones((3, 4)),
            np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]]),
        ):
            with self.subTest(elevation=elevation):
                hierarchy = build_depression_hierarchy(elevation)
                np.testing.assert_array_equal(hierarchy.basin_labels, 0)
                np.testing.assert_array_equal(hierarchy.basin_sinks, [-1])

    def test_equal_height_pool_remains_one_basin(self) -> None:
        hierarchy = build_depression_hierarchy([[2] * 4, [2, 1, 1, 2], [2] * 4])
        result = map_volume_depressions(hierarchy, minimum_volume_m3=1, pixel_area_m2=1)
        self.assertEqual(result.catchment_labels.max(), 1)
        np.testing.assert_array_equal(result.storage_volume_m3[1:], [2])

    def test_original_heights_are_not_rounded(self) -> None:
        elevation = [[13.7515] * 3, [13.7515, 13.749, 13.7515], [13.7515] * 3]
        hierarchy = build_depression_hierarchy(elevation)
        rejected = map_volume_depressions(hierarchy, minimum_volume_m3=0.01, pixel_area_m2=1)
        self.assertEqual(rejected.catchment_labels.max(), 0)
        kept = map_volume_depressions(hierarchy, minimum_volume_m3=0.001, pixel_area_m2=1)
        self.assertAlmostEqual(kept.storage_volume_m3[1], 0.0025)

    def test_float32_input_matches_the_same_values_in_float64(self) -> None:
        rng = np.random.default_rng(11)
        for case in range(20):
            elevation = (rng.integers(0, 6, size=(25, 30)) * 0.37 + 10).astype(np.float32)
            elevation[rng.random(elevation.shape) < 0.05] = np.nan
            results = [
                build_depression_map(grid, minimum_volume_m3=0.05, pixel_area_m2=0.16)
                for grid in (elevation, elevation.astype(np.float64))
            ]
            with self.subTest(case=case):
                single, double = results
                for name in ("catchment_labels", "depression_labels", "depth_at_spill_m", "valid_mask"):
                    np.testing.assert_array_equal(getattr(single, name), getattr(double, name))
                self.assertEqual(single.watersheds, double.watersheds)
                self.assertEqual(single.capacity_graph.nodes, double.capacity_graph.nodes)
                self.assertEqual(single.capacity_graph.connections, double.capacity_graph.connections)
                for name in ("curve_offsets", "curve_volume_m3", "curve_level_m", "ground_elevation_m"):
                    np.testing.assert_array_equal(
                        getattr(single.capacity_graph, name), getattr(double.capacity_graph, name),
                    )

    def test_valid_island_without_boundary_connection_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "no path"):
            build_depression_hierarchy([[np.nan] * 3, [np.nan, 0, np.nan], [np.nan] * 3])

    def test_invalid_inputs_raise(self) -> None:
        for elevation in ([], [1, 2], [[np.nan]]):
            with self.subTest(elevation=elevation):
                with self.assertRaises(ValueError):
                    build_depression_hierarchy(elevation)


class SpillPointTests(unittest.TestCase):
    def test_spill_marks_inside_pixel_before_unique_outlet(self) -> None:
        elevation = np.full((5, 5), 9.0)
        elevation[2, 2] = 0
        elevation[2, 3] = 2
        elevation[2, 4] = 1
        hierarchy = build_depression_hierarchy(elevation)
        result = map_volume_depressions(hierarchy, minimum_volume_m3=1, pixel_area_m2=1)
        edges = find_spill_edges(hierarchy, result)
        np.testing.assert_array_equal(edges, [[-1, -1], [13, 14]])
        self.assertEqual(result.catchment_labels.ravel()[edges[1, 0]], 1)
        self.assertEqual(result.catchment_labels.ravel()[edges[1, 1]], 0)
        self.assertEqual(max(elevation.ravel()[edges[1]]), result.spill_elevation_m[1])

    def test_equal_spills_choose_deterministic_edge_to_other_group(self) -> None:
        hierarchy = build_depression_hierarchy([[5] * 5, [5, 0, 2, 1, 5], [5] * 5])
        result = map_volume_depressions(hierarchy, minimum_volume_m3=0.5, pixel_area_m2=1)
        edges = find_spill_edges(hierarchy, result)
        for group, (source, target) in enumerate(edges[1:], start=1):
            self.assertEqual(result.catchment_labels.ravel()[source], group)
            self.assertNotEqual(result.catchment_labels.ravel()[target], group)
            self.assertEqual(max(hierarchy.elevation.ravel()[[source, target]]), 2)
        np.testing.assert_array_equal(edges, [[-1, -1], [7, 8], [8, 7]])

    def test_spill_is_reachable_from_retained_pool_not_disconnected_pocket(self) -> None:
        hierarchy = build_depression_hierarchy([
            [4] * 9, [4, 0, 3, 1, 1, 1, 1, 1, 2], [4] * 9,
        ])
        result = map_volume_depressions(hierarchy, minimum_volume_m3=4, pixel_area_m2=1)
        np.testing.assert_array_equal(find_spill_edges(hierarchy, result)[1], [16, 17])

    def test_empty_groups_have_only_unused_edge(self) -> None:
        hierarchy = build_depression_hierarchy(np.ones((3, 3)))
        result = map_volume_depressions(hierarchy, minimum_volume_m3=1, pixel_area_m2=1)
        np.testing.assert_array_equal(find_spill_edges(hierarchy, result), [[-1, -1]])


class VolumeDepressionTests(unittest.TestCase):
    def test_broad_shallow_basin_qualifies_by_volume(self) -> None:
        elevation = np.ones((5, 7))
        elevation[1:4, 1:4] = 0.9
        elevation[2, 5] = 0
        hierarchy = build_depression_hierarchy(elevation)
        volume = map_volume_depressions(hierarchy, minimum_volume_m3=0.5, pixel_area_m2=1)
        self.assertEqual(volume.catchment_labels.max(), 2)
        np.testing.assert_allclose(volume.storage_volume_m3[1:], [0.9, 1])
        small_pixels = map_volume_depressions(hierarchy, minimum_volume_m3=0.5, pixel_area_m2=0.25)
        self.assertEqual(small_pixels.catchment_labels.max(), 0)

    def test_volume_threshold_is_inclusive(self) -> None:
        hierarchy = build_depression_hierarchy([[1, 1, 1], [1, 0.5, 1], [1, 1, 1]])
        kept = map_volume_depressions(hierarchy, minimum_volume_m3=0.5, pixel_area_m2=1)
        self.assertEqual(kept.catchment_labels[1, 1], 1)
        self.assertEqual(kept.storage_volume_m3[1], 0.5)
        removed = map_volume_depressions(hierarchy, minimum_volume_m3=0.5001, pixel_area_m2=1)
        self.assertEqual(removed.catchment_labels.max(), 0)

    def test_nested_small_storage_basins_merge(self) -> None:
        hierarchy = build_depression_hierarchy([[5] * 5, [5, 0, 2, 1, 5], [5] * 5])
        separate = map_volume_depressions(hierarchy, minimum_volume_m3=1, pixel_area_m2=1)
        np.testing.assert_allclose(separate.storage_volume_m3[1:], [2, 1])
        merged = map_volume_depressions(hierarchy, minimum_volume_m3=1.5, pixel_area_m2=1)
        np.testing.assert_allclose(merged.storage_volume_m3[1:], [12])
        self.assertEqual(merged.catchment_labels.max(), 1)
        removed = map_volume_depressions(hierarchy, minimum_volume_m3=13, pixel_area_m2=1)
        self.assertEqual(removed.catchment_labels.max(), 0)

    def test_qualified_basin_keeps_bottom_when_deeper_small_pocket_joins(self) -> None:
        hierarchy = build_depression_hierarchy([
            [4] * 9, [4, 0, 3, 1, 1, 1, 1, 1, 2], [4] * 9,
        ])
        result = map_volume_depressions(hierarchy, minimum_volume_m3=4, pixel_area_m2=1)
        self.assertEqual(result.catchment_labels.max(), 1)
        self.assertEqual(result.sink_indices[1], 12)
        self.assertEqual(result.catchment_labels[1, 1], 1)
        self.assertEqual(result.depression_labels[1, 1], 0)
        self.assertEqual(result.storage_volume_m3[1], 5)

    def test_child_storage_connecting_exactly_at_spill_is_included(self) -> None:
        hierarchy = build_depression_hierarchy([
            [3] * 8, [3, 1, 2, 1, 2, 0, 0, 3], [3] * 8,
        ])
        result = map_volume_depressions(hierarchy, minimum_volume_m3=1.5, pixel_area_m2=1)
        np.testing.assert_allclose(result.storage_volume_m3[1:], [2, 4])
        self.assertEqual(result.depression_labels[1, 1], result.depression_labels[1, 3])
        self.assertGreater(result.depression_labels[1, 1], 0)
        self.assertEqual(result.depression_labels[1, 2], 0)

    def test_nodata_does_not_contribute_storage(self) -> None:
        elevation = np.ma.array(
            [[2] * 4, [2, 1, 1, 2], [2] * 4],
            mask=[[False] * 4, [False, False, True, False], [False] * 4],
            dtype=np.float64,
        )
        for data in (elevation, *(elevation.filled(value) for value in (np.nan, np.inf, -np.inf))):
            with self.subTest(data=data):
                result = map_volume_depressions(
                    build_depression_hierarchy(data), minimum_volume_m3=0.2, pixel_area_m2=0.25,
                )
                self.assertEqual(result.storage_volume_m3[1], 0.25)
                self.assertTrue(np.isnan(result.depth_at_spill_m[1, 2]))

    def test_flat_open_domain_has_no_storage_groups(self) -> None:
        result = map_volume_depressions(
            build_depression_hierarchy(np.ones((3, 3))), minimum_volume_m3=0.1, pixel_area_m2=0.16,
        )
        self.assertEqual(result.catchment_labels.max(), 0)
        self.assertEqual(result.storage_volume_m3.size, 1)

    def test_invalid_volume_or_pixel_area_raises(self) -> None:
        hierarchy = build_depression_hierarchy(np.ones((3, 3)))
        for value in (0, -1, np.inf, np.nan):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    map_volume_depressions(hierarchy, minimum_volume_m3=value, pixel_area_m2=1)
                with self.assertRaises(ValueError):
                    map_volume_depressions(hierarchy, minimum_volume_m3=1, pixel_area_m2=value)


if __name__ == "__main__":
    unittest.main()
