import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon

from aquagraph.preparation import prepare_landscape
from aquagraph.terrain import build_depression_map
from aquagraph.preparation.surfaces import (
    SEWERED_HOUSE, SEWERED_STREET, add_surface_areas, create_surface_mapping,
)


class SurfaceMappingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.land_cover = self.root / "land.gpkg"
        self.soil = self.root / "soil.geojson"
        self.config = self.root / "config.yaml"
        self.config.write_text("road_widths_m:\n  Lille vej: 0.4\n  Fiktiv: null\n", encoding="utf-8")
        self.transform = from_origin(500000, 6300000, 0.4, 0.4)
        self.valid = np.ones((6, 6), dtype=bool)
        self.valid[5, 5] = False
        house = self.cells(1, 3, 1, 3)
        self.write_houses([house, house])
        self.write_roads(
            [
                LineString([self.transform * (-1, 2.5), self.transform * (7, 2.5)]),
                LineString([self.transform * (2.5, -1), self.transform * (2.5, 7)]),
                LineString([self.transform * (-1, 4.5), self.transform * (7, 4.5)]),
            ],
            ["Lille vej", "Lille vej", "Fiktiv"],
        )
        self.write_soils(
            [self.cells(0, 5, 0, 3), self.cells(0, 6, 3, 6)], [1, 4],
        )

    def cells(self, row_start, row_end, col_start, col_end):
        return Polygon([
            self.transform * (col_start, row_start), self.transform * (col_end, row_start),
            self.transform * (col_end, row_end), self.transform * (col_start, row_end),
        ])

    def write_houses(self, geometries, crs="EPSG:25832"):
        gpd.GeoDataFrame(geometry=geometries, crs=crs).to_file(
            self.land_cover, layer="bygning", driver="GPKG",
        )

    def write_roads(self, geometries, categories, crs="EPSG:25832"):
        gpd.GeoDataFrame(
            {"vejkategori": categories}, geometry=geometries, crs=crs,
        ).to_file(self.land_cover, layer="vejmidte", driver="GPKG")

    def write_soils(self, geometries, codes, crs="EPSG:25832"):
        gpd.GeoDataFrame({"JB_nr": codes}, geometry=geometries, crs=crs).to_file(
            self.soil, driver="GeoJSON",
        )

    def create(self, **kwargs):
        return create_surface_mapping(
            self.land_cover, self.soil, transform=self.transform,
            crs=CRS.from_epsg(25832), valid_mask=self.valid, config_path=self.config,
            **kwargs,
        )

    def write_sewers(self, geometries, existing, planned=None, *, reproject=False):
        frame = gpd.GeoDataFrame(
            {"type1201a": existing, "type1201b": planned or existing},
            geometry=geometries, crs="EPSG:25832",
        )
        if reproject:
            frame = frame.to_crs(4326)
        path = self.root / "sewers.geojson"
        frame.to_file(path, driver="GeoJSON")
        return path

    def expected(self):
        expected = np.where(np.indices((6, 6))[1] < 3, 4, 7).astype(np.uint8)
        expected[5, :2] = 1
        expected[2, :] = 3
        expected[:, 2] = 3
        expected[1:3, 1:3] = 2
        expected[5, 5] = 0
        return expected

    def test_exact_grid_priority_overlaps_gaps_nodata_and_no_output_files(self):
        before = set(self.root.iterdir())
        actual = self.create()
        np.testing.assert_array_equal(actual, self.expected())
        self.assertEqual(actual.dtype, np.uint8)
        self.assertEqual(set(self.root.iterdir()), before)
        with patch("aquagraph.preparation.surfaces._TILE_SIZE", 2):
            np.testing.assert_array_equal(self.create(), actual)

    def test_reprojects_vector_layers_before_buffering_in_metres(self):
        for layer in ("bygning", "vejmidte"):
            frame = gpd.read_file(self.land_cover, layer=layer).to_crs(4326)
            frame.to_file(self.land_cover, layer=layer, driver="GPKG")
        soils = gpd.read_file(self.soil).to_crs(4326)
        soils.to_file(self.soil, driver="GeoJSON")
        np.testing.assert_array_equal(self.create(), self.expected())

    def test_road_just_outside_grid_is_included_if_buffer_reaches_inside(self):
        self.config.write_text("road_widths_m:\n  Lille vej: 0.8\n", encoding="utf-8")
        self.write_roads(
            [LineString([(499999.9, 6299997), (499999.9, 6300001)])], ["Lille vej"],
        )
        self.assertTrue(np.all(self.create()[:, 0] == 3))

    def test_fictitious_segments_need_no_width_and_are_ignored(self):
        self.config.write_text("road_widths_m: {}\n", encoding="utf-8")
        self.write_roads(
            [LineString([self.transform * (-1, 2.5), self.transform * (7, 2.5)])],
            ["Fiktiv"],
        )
        mapping = self.create()
        self.assertNotIn(3, np.unique(mapping))
        self.assertEqual(mapping[2, 0], 4)

    def test_unconfigured_and_null_road_widths_are_explicit_errors(self):
        for config in (
            "road_widths_m: {}\n",
            "road_widths_m:\n  Lille vej: null\n",
        ):
            self.config.write_text(config, encoding="utf-8")
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "Lille vej"):
                self.create()

    def test_invalid_widths_are_rejected(self):
        for value in ("0", "-1", ".nan", ".inf", "true"):
            self.config.write_text(f"road_widths_m:\n  Lille vej: {value}\n", encoding="utf-8")
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive"):
                self.create()

    def test_exposed_different_soil_types_cannot_silently_overwrite(self):
        self.write_soils([self.cells(0, 6, 0, 6)] * 2, [1, 4])
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.create()

    def test_same_soil_duplicates_and_conflicts_beneath_houses_are_harmless(self):
        self.write_soils(
            [self.cells(0, 6, 0, 6)] * 2 + [self.cells(1, 3, 1, 3)],
            [1, 1, 4],
        )
        actual = self.create()
        self.assertEqual(actual[0, 0], 4)
        self.assertEqual(actual[1, 1], 2)

    def test_invalid_soil_codes_cannot_wrap_uint8(self):
        for code in (-1, 0, 1.5, 253):
            self.write_soils([self.cells(0, 6, 0, 6)], [code])
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "JB_nr"):
                self.create()
        self.write_soils([self.cells(0, 6, 0, 6)], [252])
        self.assertEqual(self.create()[0, 0], 255)

    def test_rotated_grid_uses_its_affine_pixel_centres(self):
        self.transform = (
            Affine.translation(500000, 6300000) * Affine.rotation(20) * Affine.scale(0.4, -0.4)
        )
        self.valid = np.ones((3, 3), dtype=bool)
        self.write_houses([self.cells(1, 2, 1, 2)])
        self.write_roads(
            [LineString([self.transform * (0, 0), self.transform * (3, 3)])], ["Fiktiv"],
        )
        self.write_soils([self.cells(0, 3, 0, 3)], [6])
        expected = np.full((3, 3), 9, dtype=np.uint8)
        expected[1, 1] = 2
        np.testing.assert_array_equal(self.create(), expected)

    def test_existing_sewer_types_split_only_impervious_pixels_and_ignore_plans(self):
        baseline = self.expected()
        for existing in range(1, 7):
            path = self.write_sewers(
                [self.cells(0, 6, 0, 6)], [existing],
                planned=[5 if existing in (1, 2, 4) else 2],
            )
            expected = baseline.astype(np.uint16)
            if existing in (1, 2, 4):
                expected[baseline == 2] = SEWERED_HOUSE
                expected[baseline == 3] = SEWERED_STREET
            with self.subTest(existing=existing):
                before = set(self.root.iterdir())
                actual = self.create(sewer_catchments=path)
                self.assertEqual(actual.dtype, np.uint16)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(set(self.root.iterdir()), before)

    def test_sewer_boundaries_holes_reprojection_and_tile_size_preserve_exclusive_classes(self):
        outer = self.cells(0, 6, 0, 4)
        hole = self.cells(1, 2, 1, 2)
        polygon = Polygon(outer.exterior.coords, [hole.exterior.coords])
        path = self.write_sewers([polygon, polygon], [2, 2], reproject=True)
        expected = self.expected().astype(np.uint16)
        inside = np.indices(self.valid.shape)[1] < 4
        inside[1, 1] = False
        expected[(expected == 2) & inside] = SEWERED_HOUSE
        expected[(expected == 3) & inside] = SEWERED_STREET
        with patch("aquagraph.preparation.surfaces._TILE_SIZE", 2):
            np.testing.assert_array_equal(self.create(sewer_catchments=path), expected)

    def test_sewer_data_outside_grid_leaves_every_surface_nonsewered(self):
        path = self.write_sewers([self.cells(20, 30, 20, 30)], [2])
        np.testing.assert_array_equal(self.create(sewer_catchments=path), self.expected())

    def test_sewer_codes_do_not_collide_with_highest_supported_soil_code(self):
        self.write_soils([self.cells(0, 6, 0, 6)], [252])
        path = self.write_sewers([self.cells(0, 6, 0, 6)], [2])
        actual = self.create(sewer_catchments=path)
        self.assertEqual(actual[0, 0], 255)
        self.assertEqual(actual[1, 1], SEWERED_HOUSE)
        self.assertEqual(actual[2, 0], SEWERED_STREET)
        self.assertEqual(actual[5, 5], 0)

    def test_invalid_or_missing_existing_sewer_types_raise(self):
        for code in (None, 0, 7, 2.5, "2", True):
            path = self.write_sewers([self.cells(0, 6, 0, 6)], [code])
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "type1201a"):
                self.create(sewer_catchments=path)
        gpd.GeoDataFrame(
            {"type1201b": [2]}, geometry=[self.cells(0, 6, 0, 6)], crs="EPSG:25832",
        ).to_file(path, driver="GeoJSON")
        with self.assertRaisesRegex(ValueError, "type1201a"):
            self.create(sewer_catchments=path)

    def test_sewered_wins_overlaps_and_warns_for_all_affected_pixels(self):
        path = self.write_sewers([self.cells(0, 6, 0, 6)] * 2, [2, 5])
        expected = self.expected().astype(np.uint16)
        expected[expected == 2] = SEWERED_HOUSE
        expected[expected == 3] = SEWERED_STREET
        with (
            patch("aquagraph.preparation.surfaces._TILE_SIZE", 2),
            self.assertWarnsRegex(UserWarning, r"12 house/street pixels \(1\.92 m\^2\)"),
        ):
            actual = self.create(sewer_catchments=path)
        np.testing.assert_array_equal(actual, expected)

    def test_invalid_sewer_type_fails_before_depression_map_is_built(self):
        terrain = self.root / "terrain.tif"
        height, width = self.valid.shape
        with rasterio.open(
            terrain, "w", driver="GTiff", height=height, width=width,
            count=1, dtype="float32", crs="EPSG:25832", transform=self.transform,
        ):
            pass
        path = self.write_sewers([self.cells(0, 6, 0, 6)], [7])
        with (
            patch(
                "aquagraph.preparation.landscape.merge_terrain_surface",
                return_value=np.zeros(self.valid.shape, dtype=np.float32),
            ),
            patch("aquagraph.preparation.landscape.build_depression_map") as build,
            self.assertRaisesRegex(ValueError, "type1201a must contain integer codes 1 through 6"),
        ):
            prepare_landscape(
                terrain, self.root / "surface.tif", self.land_cover,
                soil_properties=self.soil, sewer_catchments=path, burn_culverts=False,
            )
        build.assert_not_called()


class SurfaceAreaAggregationTests(unittest.TestCase):
    def setUp(self):
        self.depressions = build_depression_map(
            [[5] * 5, [5, 0, 2, 1, 5], [5] * 5],
            minimum_volume_m3=0.05, pixel_area_m2=0.16,
        )
        self.mapping = np.ones((3, 5), dtype=np.uint8)
        self.mapping[1, 1:4] = [2, 3, 9]

    def test_leaf_areas_parent_sums_and_shared_records_without_retaining_raster(self):
        result = add_surface_areas(self.depressions, self.mapping)
        self.assertIs(result.catchment_labels, self.depressions.catchment_labels)
        self.assertIs(result.capacity_graph.leaf_labels, self.depressions.catchment_labels)
        first, second = result.watersheds
        self.assertEqual(first.surface_areas.house_area_m2, 0.16)
        self.assertEqual(first.surface_areas.street_area_m2, 0.16)
        self.assertEqual(second.surface_areas.soil_areas_m2, {6: 0.16})
        parent = result.capacity_graph.node(3).surface_areas
        self.assertAlmostEqual(parent.total_area_m2, 0.48)
        self.assertEqual(parent.house_area_m2, 0.16)
        self.assertEqual(parent.street_area_m2, 0.16)
        self.assertEqual(parent.soil_areas_m2, {6: 0.16})
        for watershed in result.watersheds:
            self.assertAlmostEqual(
                watershed.surface_areas.total_area_m2, watershed.catchment_area_m2,
            )
            self.assertIs(
                watershed.surface_areas,
                result.capacity_graph.node(watershed.watershed_id).surface_areas,
            )
        self.assertIsNone(self.depressions.watersheds[0].surface_areas)
        self.assertIsNone(self.depressions.capacity_graph.node(1).surface_areas)
        np.testing.assert_array_equal(self.mapping[1], [1, 2, 3, 9, 1])

    def test_unknown_ground_counts_toward_total_catchment_area(self):
        self.mapping[:] = 1
        result = add_surface_areas(self.depressions, self.mapping)
        for watershed in result.watersheds:
            self.assertEqual(
                watershed.surface_areas.unknown_area_m2, watershed.catchment_area_m2,
            )

    def test_sewered_areas_are_subsets_and_parents_sum_children_without_soil_collision(self):
        mapping = self.mapping.astype(np.uint16)
        mapping[1, 1:4] = [SEWERED_HOUSE, SEWERED_STREET, 255]
        result = add_surface_areas(self.depressions, mapping)
        first, second = result.watersheds
        self.assertEqual(first.surface_areas.sewered_house_area_m2, 0.16)
        self.assertEqual(first.surface_areas.sewered_street_area_m2, 0.16)
        self.assertEqual(second.surface_areas.soil_areas_m2, {252: 0.16})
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
        np.testing.assert_array_equal(mapping[1], [1, SEWERED_HOUSE, SEWERED_STREET, 255, 1])

    def test_shape_dtype_and_nodata_must_match_depressions(self):
        for mapping in (
            self.mapping[:, :-1], self.mapping.astype(np.int16),
            np.zeros(self.mapping.shape, dtype=np.uint8),
            np.full(self.mapping.shape, 258, dtype=np.uint16),
        ):
            with self.subTest(shape=mapping.shape, dtype=mapping.dtype), self.assertRaises(ValueError):
                add_surface_areas(self.depressions, mapping)
        elevation = np.ones((3, 3))
        elevation[1, 1] = np.nan
        depressions = build_depression_map(
            elevation, minimum_volume_m3=1, pixel_area_m2=0.16,
        )
        with self.assertRaisesRegex(ValueError, "NoData"):
            add_surface_areas(depressions, np.ones((3, 3), dtype=np.uint8))

    def test_no_qualifying_watersheds_is_supported(self):
        depressions = build_depression_map(
            np.ones((3, 3)), minimum_volume_m3=1, pixel_area_m2=0.16,
        )
        result = add_surface_areas(depressions, np.ones((3, 3), dtype=np.uint8))
        self.assertEqual(result.watersheds, ())
        self.assertEqual(result.capacity_graph.nodes, ())


if __name__ == "__main__":
    unittest.main()
