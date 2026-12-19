import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import Affine
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon

from aquagraph.inputs import LandscapeInputs
from aquagraph.preparation import prepare_landscape
from aquagraph.terrain import build_depression_map
from aquagraph.preparation.surfaces import (
    PAVED, SEWERED_HOUSE, SEWERED_PAVED, SEWERED_STREET, add_surface_areas, create_surface_mapping, soil_classes,
)

SOIL_LABELS = ("A", "B", "C", "D")


class SurfaceMappingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.transform = from_origin(500000, 6300000, 0.4, 0.4)
        self.valid = np.ones((6, 6), dtype=bool)
        self.valid[5, 5] = False
        house = self.cells(1, 3, 1, 3)
        self.buildings = self.layer([house, house])
        self.roads = self.layer(
            [
                LineString([self.transform * (-1, 2.5), self.transform * (7, 2.5)]),
                LineString([self.transform * (2.5, -1), self.transform * (2.5, 7)]),
            ],
            width_m=[0.4, 0.4],
        )
        self.soil = self.layer(
            [self.cells(0, 5, 0, 3), self.cells(0, 6, 3, 6)], soil_class=["A", "D"],
        )

    def cells(self, row_start, row_end, col_start, col_end):
        return Polygon([
            self.transform * (col_start, row_start), self.transform * (col_end, row_start),
            self.transform * (col_end, row_end), self.transform * (col_start, row_end),
        ])

    def layer(self, geometries, **columns):
        return gpd.GeoDataFrame(columns, geometry=geometries, crs="EPSG:25832")

    def create(self, **kwargs):
        return create_surface_mapping(
            self.buildings, self.roads, soil=self.soil,
            transform=self.transform, valid_mask=self.valid, **kwargs,
        )

    def expected(self):
        expected = np.where(np.indices((6, 6))[1] < 3, 4, 5).astype(np.uint8)
        expected[5, :2] = 1
        expected[2, :] = 3
        expected[:, 2] = 3
        expected[1:3, 1:3] = 2
        expected[5, 5] = 0
        return expected

    def test_exact_grid_priority_overlaps_gaps_and_nodata(self):
        actual = self.create()
        np.testing.assert_array_equal(actual, self.expected())
        self.assertEqual(actual.dtype, np.uint8)
        with patch("aquagraph.preparation.surfaces._TILE_SIZE", 2):
            np.testing.assert_array_equal(self.create(), actual)

    def test_road_just_outside_grid_is_included_if_buffer_reaches_inside(self):
        self.roads = self.layer(
            [LineString([(499999.9, 6299997), (499999.9, 6300001)])], width_m=[0.8],
        )
        self.assertTrue(np.all(self.create()[:, 0] == 3))

    def test_exposed_different_soil_types_cannot_silently_overwrite(self):
        self.soil = self.layer([self.cells(0, 6, 0, 6)] * 2, soil_class=["A", "D"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.create()

    def test_same_soil_duplicates_and_conflicts_beneath_houses_are_harmless(self):
        self.soil = self.layer(
            [self.cells(0, 6, 0, 6)] * 2 + [self.cells(1, 3, 1, 3)],
            soil_class=["A", "A", "D"],
        )
        actual = self.create()
        self.assertEqual(actual[0, 0], 4)
        self.assertEqual(actual[1, 1], 2)

    def test_rotated_grid_uses_its_affine_pixel_centres(self):
        self.transform = (
            Affine.translation(500000, 6300000) * Affine.rotation(20) * Affine.scale(0.4, -0.4)
        )
        self.valid = np.ones((3, 3), dtype=bool)
        self.buildings = self.layer([self.cells(1, 2, 1, 2)])
        self.roads = self.layer([], width_m=[])
        self.soil = self.layer([self.cells(0, 3, 0, 3)], soil_class=["C"])
        expected = np.full((3, 3), 4, dtype=np.uint8)
        expected[1, 1] = 2
        np.testing.assert_array_equal(self.create(), expected)

    def test_sewered_layer_splits_only_impervious_pixels(self):
        expected = self.expected().astype(np.uint16)
        expected[expected == 2] = SEWERED_HOUSE
        expected[expected == 3] = SEWERED_STREET
        actual = self.create(sewered=self.layer([self.cells(0, 6, 0, 6)]))
        self.assertEqual(actual.dtype, np.uint16)
        np.testing.assert_array_equal(actual, expected)

    def test_sewer_boundaries_holes_and_tile_size_preserve_exclusive_classes(self):
        outer = self.cells(0, 6, 0, 4)
        hole = self.cells(1, 2, 1, 2)
        polygon = Polygon(outer.exterior.coords, [hole.exterior.coords])
        sewered = self.layer([polygon, polygon])
        expected = self.expected().astype(np.uint16)
        inside = np.indices(self.valid.shape)[1] < 4
        inside[1, 1] = False
        expected[(expected == 2) & inside] = SEWERED_HOUSE
        expected[(expected == 3) & inside] = SEWERED_STREET
        with patch("aquagraph.preparation.surfaces._TILE_SIZE", 2):
            np.testing.assert_array_equal(self.create(sewered=sewered), expected)

    def test_paved_ranks_below_house_and_street_and_above_soil_and_unknown(self):
        paved = self.layer([self.cells(0, 6, 0, 6)])
        expected = self.expected().astype(np.uint16)
        expected[np.isin(expected, (1, 4, 5))] = PAVED
        actual = self.create(paved=paved)
        self.assertEqual(actual.dtype, np.uint16)
        np.testing.assert_array_equal(actual, expected)
        with patch("aquagraph.preparation.surfaces._TILE_SIZE", 2):
            np.testing.assert_array_equal(self.create(paved=paved), expected)

    def test_sewered_layer_splits_paved_pixels_like_house_and_street(self):
        sewered = self.layer([self.cells(0, 6, 0, 4)])
        paved = self.layer([self.cells(3, 6, 0, 6)])
        rows, cols = np.indices(self.valid.shape)
        inside = cols < 4
        expected = self.expected().astype(np.uint16)
        paved_cells = (rows >= 3) & np.isin(expected, (1, 4, 5))
        expected[(expected == 2) & inside] = SEWERED_HOUSE
        expected[(expected == 3) & inside] = SEWERED_STREET
        expected[paved_cells] = PAVED
        expected[paved_cells & inside] = SEWERED_PAVED
        with patch("aquagraph.preparation.surfaces._TILE_SIZE", 2):
            np.testing.assert_array_equal(self.create(sewered=sewered, paved=paved), expected)

    def test_empty_paved_layer_changes_no_class(self):
        actual = self.create(paved=self.layer([]))
        np.testing.assert_array_equal(actual, self.expected())

    def test_prepare_landscape_classifies_the_paved_layer(self):
        terrain = self.root / "flat.tif"
        height, width = self.valid.shape
        with rasterio.open(
            terrain, "w", driver="GTiff", height=height, width=width,
            count=1, dtype="float32", crs="EPSG:25832", transform=self.transform,
            nodata=-9999, tiled=True, blockxsize=16, blockysize=16,
        ) as dataset:
            dataset.write(np.ones((1, height, width), dtype=np.float32))
        paved = self.layer([self.cells(0, 6, 0, 6)])
        inputs = LandscapeInputs(terrain, self.buildings, self.roads, soil=self.soil, paved=paved)
        mapping = prepare_landscape(inputs).surface_mapping
        np.testing.assert_array_equal(np.unique(mapping), [2, 3, PAVED])

    def test_sewer_data_outside_grid_leaves_every_surface_nonsewered(self):
        sewered = self.layer([self.cells(20, 30, 20, 30)])
        np.testing.assert_array_equal(self.create(sewered=sewered), self.expected())

    def test_open_soil_labels_get_codes_in_sorted_order(self):
        self.soil = self.layer(
            [self.cells(0, 6, 0, 3), self.cells(0, 6, 3, 6)],
            soil_class=["fine sand", "coarse sand"],
        )
        self.assertEqual(soil_classes(self.soil), ("coarse sand", "fine sand"))
        actual = self.create()
        self.assertEqual(actual[0, 0], 5)
        self.assertEqual(actual[0, 5], 4)

    def test_too_many_soil_classes_for_the_class_raster_raise(self):
        labels = [f"class {index}" for index in range(253)]
        self.soil = self.layer([self.cells(0, 6, 0, 6)] * 253, soil_class=labels)
        with self.assertRaisesRegex(ValueError, "252 soil classes"):
            self.create()

    def test_sewer_codes_do_not_collide_with_highest_soil_code(self):
        self.soil = self.layer([self.cells(0, 6, 0, 6)], soil_class=["D"])
        actual = self.create(sewered=self.layer([self.cells(0, 6, 0, 6)]))
        self.assertEqual(actual[0, 0], 4)
        self.assertEqual(actual[1, 1], SEWERED_HOUSE)
        self.assertEqual(actual[2, 0], SEWERED_STREET)
        self.assertEqual(actual[5, 5], 0)

    def test_overlapping_soil_groups_fail_before_depression_map_is_built(self):
        terrain = self.root / "terrain.tif"
        height, width = self.valid.shape
        with rasterio.open(
            terrain, "w", driver="GTiff", height=height, width=width,
            count=1, dtype="float32", crs="EPSG:25832", transform=self.transform,
            nodata=-9999, tiled=True, blockxsize=16, blockysize=16,
        ) as dataset:
            dataset.write(np.ones((1, height, width), dtype=np.float32))
        self.soil = self.layer([self.cells(0, 6, 0, 6)] * 2, soil_class=["A", "D"])
        inputs = LandscapeInputs(terrain, self.buildings, self.roads, soil=self.soil)
        with (
            patch("aquagraph.preparation.landscape.build_depression_map_and_flow_paths") as build,
            self.assertRaisesRegex(ValueError, "overlap"),
        ):
            prepare_landscape(inputs)
        build.assert_not_called()


class SurfaceAreaAggregationTests(unittest.TestCase):
    def setUp(self):
        self.depressions = build_depression_map(
            [[5] * 5, [5, 0, 2, 1, 5], [5] * 5],
            minimum_volume_m3=0.05, pixel_area_m2=0.16,
        )
        self.mapping = np.ones((3, 5), dtype=np.uint8)
        self.mapping[1, 1:4] = [2, 3, 6]

    def test_leaf_areas_parent_sums_and_shared_records_without_retaining_raster(self):
        result = add_surface_areas(self.depressions, self.mapping, SOIL_LABELS)
        self.assertIs(result.catchment_labels, self.depressions.catchment_labels)
        self.assertIs(result.capacity_graph.leaf_labels, self.depressions.catchment_labels)
        first, second = result.catchments
        self.assertEqual(first.surface_areas.house_area_m2, 0.16)
        self.assertEqual(first.surface_areas.street_area_m2, 0.16)
        self.assertEqual(second.surface_areas.soil_areas_m2, {"C": 0.16})
        parent = result.capacity_graph.node(3).surface_areas
        self.assertAlmostEqual(parent.total_area_m2, 0.48)
        self.assertEqual(parent.house_area_m2, 0.16)
        self.assertEqual(parent.street_area_m2, 0.16)
        self.assertEqual(parent.soil_areas_m2, {"C": 0.16})
        for catchment in result.catchments:
            self.assertAlmostEqual(
                catchment.surface_areas.total_area_m2, catchment.catchment_area_m2,
            )
            self.assertIs(
                catchment.surface_areas,
                result.capacity_graph.node(catchment.catchment_id).surface_areas,
            )
        self.assertIsNone(self.depressions.catchments[0].surface_areas)
        self.assertIsNone(self.depressions.capacity_graph.node(1).surface_areas)
        np.testing.assert_array_equal(self.mapping[1], [1, 2, 3, 6, 1])

    def test_unknown_ground_counts_toward_total_catchment_area(self):
        self.mapping[:] = 1
        result = add_surface_areas(self.depressions, self.mapping, SOIL_LABELS)
        for catchment in result.catchments:
            self.assertEqual(
                catchment.surface_areas.unknown_area_m2, catchment.catchment_area_m2,
            )

    def test_sewered_areas_are_subsets_and_parents_sum_children_without_soil_collision(self):
        mapping = self.mapping.astype(np.uint16)
        mapping[1, 1:4] = [SEWERED_HOUSE, SEWERED_STREET, 7]
        result = add_surface_areas(self.depressions, mapping, SOIL_LABELS)
        first, second = result.catchments
        self.assertEqual(first.surface_areas.sewered_house_area_m2, 0.16)
        self.assertEqual(first.surface_areas.sewered_street_area_m2, 0.16)
        self.assertEqual(second.surface_areas.soil_areas_m2, {"D": 0.16})
        parent = result.capacity_graph.node(3).surface_areas
        self.assertEqual(parent.sewered_house_area_m2, 0.16)
        self.assertEqual(parent.sewered_street_area_m2, 0.16)
        for node in result.capacity_graph.nodes:
            areas = node.surface_areas
            self.assertEqual(areas.nonsewered_house_area_m2, 0)
            self.assertEqual(areas.nonsewered_street_area_m2, 0)
            self.assertEqual(areas.house_area_m2, areas.sewered_house_area_m2)
            self.assertEqual(areas.street_area_m2, areas.sewered_street_area_m2)
        self.assertAlmostEqual(parent.total_area_m2, 0.48)
        self.assertIs(first.surface_areas, result.capacity_graph.node(1).surface_areas)
        np.testing.assert_array_equal(mapping[1], [1, SEWERED_HOUSE, SEWERED_STREET, 7, 1])

    def test_paved_areas_and_their_sewered_subset_sum_into_parents(self):
        mapping = self.mapping.astype(np.uint16)
        mapping[1, 1:4] = [PAVED, SEWERED_PAVED, 7]
        result = add_surface_areas(self.depressions, mapping, SOIL_LABELS)
        first, second = result.catchments
        self.assertAlmostEqual(first.surface_areas.paved_area_m2, 0.32)
        self.assertEqual(first.surface_areas.sewered_paved_area_m2, 0.16)
        self.assertEqual(first.surface_areas.house_area_m2, 0)
        self.assertEqual(first.surface_areas.street_area_m2, 0)
        self.assertEqual(second.surface_areas.paved_area_m2, 0)
        parent = result.capacity_graph.node(3).surface_areas
        self.assertAlmostEqual(parent.paved_area_m2, 0.32)
        self.assertEqual(parent.sewered_paved_area_m2, 0.16)
        for catchment in result.catchments:
            self.assertAlmostEqual(
                catchment.surface_areas.total_area_m2, catchment.catchment_area_m2,
            )

    def test_shape_dtype_and_nodata_must_match_depressions(self):
        for mapping in (
            self.mapping[:, :-1], self.mapping.astype(np.int16),
            np.zeros(self.mapping.shape, dtype=np.uint8),
            np.full(self.mapping.shape, 8, dtype=np.uint8),
            np.full(self.mapping.shape, SEWERED_PAVED + 1, dtype=np.uint16),
        ):
            with (
                self.subTest(shape=mapping.shape, dtype=mapping.dtype),
                self.assertRaises(ValueError),
            ):
                add_surface_areas(self.depressions, mapping, SOIL_LABELS)
        elevation = np.ones((3, 3))
        elevation[1, 1] = np.nan
        depressions = build_depression_map(
            elevation, minimum_volume_m3=1, pixel_area_m2=0.16,
        )
        with self.assertRaisesRegex(ValueError, "NoData"):
            add_surface_areas(depressions, np.ones((3, 3), dtype=np.uint8))

    def test_no_qualifying_catchments_is_supported(self):
        depressions = build_depression_map(
            np.ones((3, 3)), minimum_volume_m3=1, pixel_area_m2=0.16,
        )
        result = add_surface_areas(depressions, np.ones((3, 3), dtype=np.uint8))
        self.assertEqual(result.catchments, ())
        self.assertEqual(result.capacity_graph.nodes, ())


if __name__ == "__main__":
    unittest.main()
