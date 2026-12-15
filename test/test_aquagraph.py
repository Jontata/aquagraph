import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import rasterio
import yaml
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon, box

from aquagraph import Aquagraph
from aquagraph.config import DEFAULT_CONFIG_PATH
from aquagraph.preparation.elevation import merge_terrain_surface
from aquagraph.preparation.surfaces import add_surface_areas, create_surface_mapping
from aquagraph.runoff import curve_number_runoff_mm
from aquagraph.terrain import build_depression_map


class AquagraphInitializationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.transform = from_origin(500000, 6300000, 0.5, 0.5)
        terrain = np.full((7, 7), 4, dtype=np.float32)
        terrain[1:6, 1:6] = 2
        terrain[3, 3] = 0
        surface = terrain.copy()
        surface[1, 1] = 10
        for name, values in (("terrain", terrain), ("surface", surface)):
            with rasterio.open(
                self.root / f"{name}.tif", "w", driver="GTiff", height=7, width=7,
                count=1, dtype="float32", crs="EPSG:25832", transform=self.transform,
            ) as target:
                target.write(values, 1)
        gpd.GeoDataFrame(
            geometry=[box(500000.5, 6299999, 500001, 6299999.5)], crs="EPSG:25832",
        ).to_file(self.root / "buildings.gpkg", layer="bygning", driver="GPKG")
        gpd.GeoDataFrame(
            {"vejkategori": ["Lille vej"]},
            geometry=[LineString([(500010, 6300010), (500011, 6300011)])],
            crs="EPSG:25832",
        ).to_file(self.root / "buildings.gpkg", layer="vejmidte", driver="GPKG")
        gpd.GeoDataFrame(
            {"JB_nr": [6]},
            geometry=[box(500000, 6299996.5, 500003.5, 6300000)], crs="EPSG:25832",
        ).to_file(self.root / "soil.geojson", driver="GeoJSON")

    def engine(self, **kwargs):
        return Aquagraph(
            terrain_topography=self.root / "terrain.tif",
            surface_topography=self.root / "surface.tif",
            land_cover=self.root / "buildings.gpkg",
            soil_properties=self.root / "soil.geojson",
            **kwargs,
        )

    def test_initialization_merges_and_caches_without_output_files(self):
        before = set(self.root.iterdir())
        engine = self.engine()
        self.assertEqual(engine.mimimum_depression_volume_m3, 1)
        self.assertEqual(engine.depression_map.catchment_labels.shape, (7, 7))
        self.assertEqual(engine.depression_map.depression_labels[1, 1], 0)
        self.assertEqual(engine.depression_map.depth_at_spill_m[3, 3], 4)
        self.assertFalse(hasattr(engine, "elevation"))
        self.assertEqual(engine.pixel_area_m2, 0.25)
        self.assertEqual(engine.transform, self.transform)
        self.assertEqual(engine.crs.to_epsg(), 25832)
        self.assertEqual(len(engine.depression_map.watersheds), 1)
        self.assertEqual(engine.depression_map.watersheds[0].storage_volume_m3, 12.5)
        watershed = engine.depression_map.watersheds[0]
        self.assertAlmostEqual(watershed.surface_areas.total_area_m2, watershed.catchment_area_m2)
        self.assertIs(
            watershed.surface_areas,
            engine.depression_map.capacity_graph.node(watershed.watershed_id).surface_areas,
        )
        self.assertEqual(set(self.root.iterdir()), before)
        cached = engine.depression_map
        with (
            patch("aquagraph.model.prepare_landscape", side_effect=AssertionError("Must not rebuild")),
            patch("pathlib.Path.read_text", side_effect=AssertionError("Must not reload config")),
            patch("rasterio.open", side_effect=AssertionError("Must not read rasters")),
        ):
            depth = engine.simulate(52)
        self.assertEqual(depth.dtype, np.float32)
        self.assertEqual(depth.shape, cached.catchment_labels.shape)
        self.assertGreater(float(depth.max()), 0)
        self.assertGreater(engine.last_simulation.added_volume_m3, 0)
        self.assertAlmostEqual(
            engine.last_simulation.added_volume_m3,
            engine.last_simulation.retained_volume_m3 + engine.last_simulation.exterior_outflow_m3,
        )
        self.assertEqual(set(self.root.iterdir()), before)
        self.assertIs(engine.depression_map, cached)

    def test_calls_start_dry_and_do_not_retain_depth_arrays(self):
        engine = self.engine()
        first = engine.simulate(52)
        reference = weakref.ref(first)
        expected = first.copy()
        del first
        self.assertIsNone(reference())
        np.testing.assert_array_equal(engine.simulate(0), 0)
        self.assertEqual(engine.last_simulation.retained_volume_m3, 0)
        np.testing.assert_array_equal(engine.simulate(52), expected)

    def test_sewer_input_reduces_event_runoff_without_retaining_raster_or_reloading(self):
        baseline = self.engine()
        path = self.root / "sewers.geojson"
        gpd.GeoDataFrame(
            {"type1201a": [2], "type1201b": [5]},
            geometry=[box(500000, 6299996.5, 500003.5, 6300000)], crs="EPSG:25832",
        ).to_file(path, driver="GeoJSON")
        references = []

        def track_mapping(*args, **kwargs):
            mapping = create_surface_mapping(*args, **kwargs)
            references.append(weakref.ref(mapping))
            return mapping

        with patch("aquagraph.preparation.landscape.create_surface_mapping", side_effect=track_mapping):
            engine = self.engine(sewer_catchments=path)
        self.assertIsNone(references[0]())
        self.assertEqual(engine.sewer_catchments, path)
        for watershed, original in zip(
            engine.depression_map.watersheds, baseline.depression_map.watersheds,
        ):
            areas = watershed.surface_areas
            self.assertGreater(areas.sewered_house_area_m2, 0)
            self.assertEqual(areas.sewered_house_area_m2, areas.house_area_m2)
            self.assertEqual(areas.nonsewered_house_area_m2, 0)
            self.assertEqual(areas.house_area_m2, original.surface_areas.house_area_m2)
            self.assertEqual(areas.total_area_m2, original.surface_areas.total_area_m2)
        path.unlink()
        with patch("geopandas.read_file", side_effect=AssertionError("Must not reload sewers")):
            depth = engine.simulate(52)
        baseline.simulate(52)
        sewered_area = sum(
            w.surface_areas.sewered_house_area_m2 + w.surface_areas.sewered_street_area_m2
            for w in engine.depression_map.watersheds
        )
        reduction = sewered_area * (
            curve_number_runoff_mm(52, 98) - curve_number_runoff_mm(52, 85)
        ) / 1000
        self.assertGreater(reduction, 0)
        self.assertAlmostEqual(
            baseline.last_simulation.added_volume_m3 - engine.last_simulation.added_volume_m3,
            reduction,
        )
        self.assertAlmostEqual(
            engine.last_simulation.added_volume_m3,
            engine.last_simulation.retained_volume_m3 + engine.last_simulation.exterior_outflow_m3,
        )
        self.assertEqual(depth.dtype, np.float32)
        self.assertEqual(depth.shape, engine.depression_map.catchment_labels.shape)
        np.testing.assert_array_equal(engine.simulate(0), 0)
        np.testing.assert_array_equal(engine.simulate(52), depth)

    def test_invalid_rainfall_does_not_replace_the_last_successful_result(self):
        engine = self.engine()
        self.assertIsNone(engine.last_simulation)
        engine.simulate(52)
        result = engine.last_simulation
        for rainfall in (-1, np.nan, np.inf, -np.inf, True, "52"):
            with self.subTest(rainfall=rainfall), self.assertRaises(ValueError):
                engine.simulate(rainfall)
            self.assertIs(engine.last_simulation, result)

    def test_runoff_override_is_cached_and_controls_event_volumes(self):
        config = yaml.safe_load(
            DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"),
        )
        numbers = config["runoff"]["curve_numbers"]
        numbers.update(house=100, street=100, unknown=100)
        numbers["soil_fair_grass_by_hsg"] = dict.fromkeys(("A", "B", "C", "D"), 100)
        path = self.root / "runoff.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        engine = self.engine(runoff_functions=path)
        path.unlink()
        engine.simulate(52)
        expected = sum(w.catchment_area_m2 for w in engine.depression_map.watersheds) * 0.052
        self.assertAlmostEqual(engine.last_simulation.added_volume_m3, expected)

    def test_storm_runoff_routes_overflow_merges_and_preserves_mass(self):
        engine = self.engine()
        depressions = build_depression_map(
            [[5] * 5, [5, 0, 2, 1, 5], [5] * 5],
            minimum_volume_m3=0.5, pixel_area_m2=1,
        )
        engine.depression_map = add_surface_areas(
            depressions, np.ones((3, 5), dtype=np.uint8),
        )
        depths = engine.simulate(2000)
        np.testing.assert_array_equal(depths[1], [0, 3, 1, 2, 0])
        self.assertEqual(engine.last_simulation.added_volume_m3, 6)
        self.assertEqual(
            [node.node_id for node in engine.last_simulation.nodes if node.active], [3],
        )
        full = engine.simulate(5000)
        self.assertEqual(engine.last_simulation.added_volume_m3, 15)
        self.assertEqual(engine.last_simulation.retained_volume_m3, 12)
        self.assertEqual(engine.last_simulation.exterior_outflow_m3, 3)
        self.assertEqual(float(full.sum()), 12)

    def test_optional_volume_changes_retained_groups(self):
        engine = self.engine(mimimum_depression_volume_m3=13)
        self.assertEqual(engine.depression_map.watersheds, ())
        np.testing.assert_array_equal(engine.simulate(52), 0)
        self.assertEqual(engine.last_simulation.retained_volume_m3, 0)

    def test_boundaries_crop_before_merging_and_update_transform(self):
        boundaries = self.root / "boundaries.geojson"
        gpd.GeoDataFrame(
            geometry=[box(500001, 6299997.5, 500002.5, 6299999)], crs="EPSG:25832",
        ).to_crs("EPSG:4326").to_file(boundaries, driver="GeoJSON")
        engine = self.engine(simulation_boundaries=boundaries, mimimum_depression_volume_m3=0.1)
        # Reprojection can expand the outward-aligned window by one pixel.
        self.assertLess(engine.depression_map.catchment_labels.size, 49)
        self.assertNotEqual(engine.transform, self.transform)
        self.assertEqual(engine.source_shape, (7, 7))
        self.assertEqual(len(engine.depression_map.watersheds), 1)
        self.assertEqual(engine.depression_map.watersheds[0].storage_volume_m3, 0.5)

    def test_polygon_hole_is_open_outlet_not_nodata_barrier(self):
        outer = box(500000, 6299996.5, 500003.5, 6300000)
        hole = box(500001, 6299998, 500001.5, 6299998.5)
        polygon = Polygon(outer.exterior.coords, [hole.exterior.coords])
        boundaries = self.root / "boundaries.gpkg"
        gpd.GeoDataFrame(geometry=[polygon], crs="EPSG:25832").to_file(
            boundaries, driver="GPKG",
        )
        engine = self.engine(simulation_boundaries=boundaries, mimimum_depression_volume_m3=0.1)
        self.assertFalse(engine.depression_map.valid_mask[3, 2])
        self.assertEqual(engine.depression_map.watersheds, ())
        depth = engine.simulate(52)
        np.testing.assert_array_equal(np.isnan(depth), ~engine.depression_map.valid_mask)
        np.testing.assert_array_equal(depth[engine.depression_map.valid_mask], 0)

    def test_invalid_volume_is_rejected_before_io(self):
        for value in (0, -1, np.nan, np.inf):
            with self.subTest(value=value), patch("aquagraph.preparation.landscape.rasterio.open") as opening:
                with self.assertRaisesRegex(ValueError, "mimimum_depression_volume_m3"):
                    self.engine(mimimum_depression_volume_m3=value)
                opening.assert_not_called()

    def test_temporary_elevation_is_released_and_raster_handles_are_closed(self):
        elevations = []
        surface_mappings = []
        readers = []
        original_open = rasterio.open

        def track_merge(*args, **kwargs):
            elevation = merge_terrain_surface(*args, **kwargs)
            elevations.append(weakref.ref(elevation))
            return elevation

        def track_open(*args, **kwargs):
            reader = original_open(*args, **kwargs)
            readers.append(reader)
            return reader

        def track_surface_mapping(*args, **kwargs):
            self.assertEqual(len(elevations), 1)
            self.assertIsNone(elevations[0]())
            mapping = create_surface_mapping(*args, **kwargs)
            surface_mappings.append(weakref.ref(mapping))
            return mapping

        with (
            patch("aquagraph.preparation.landscape.merge_terrain_surface", side_effect=track_merge),
            patch("rasterio.open", side_effect=track_open),
            patch("aquagraph.preparation.landscape.create_surface_mapping", side_effect=track_surface_mapping),
        ):
            engine = self.engine()
        self.assertEqual(len(elevations), 1)
        self.assertIsNone(elevations[0]())
        self.assertEqual(len(surface_mappings), 1)
        self.assertIsNone(surface_mappings[0]())
        self.assertFalse(hasattr(engine, "surface_mapping"))
        self.assertTrue(readers)
        self.assertTrue(all(reader.closed for reader in readers))
        self.assertFalse(hasattr(engine, "terrain_topography"))
        self.assertFalse(hasattr(engine, "surface_topography"))
        self.assertEqual(len(engine.depression_map.watersheds), 1)
        self.assertEqual(engine.land_cover, self.root / "buildings.gpkg")
        self.assertEqual(engine.soil_properties, self.root / "soil.geojson")

    def test_simulation_renders_the_existing_result_without_another_snapshot(self):
        engine = self.engine()
        with patch(
            "aquagraph.routing.WaterSimulation.snapshot",
            side_effect=AssertionError("Must render the result already returned by add_water"),
        ):
            depth = engine.simulate(52)
        self.assertGreater(float(depth.max()), 0)
        self.assertGreater(engine.last_simulation.retained_volume_m3, 0)

    def test_render_failure_preserves_the_last_successful_result(self):
        engine = self.engine()
        engine.simulate(52)
        result = engine.last_simulation
        with patch("aquagraph.model.render_depths", side_effect=RuntimeError("Render failed")):
            with self.assertRaisesRegex(RuntimeError, "Render failed"):
                engine.simulate(100)
        self.assertIs(engine.last_simulation, result)

    def test_hidden_storage_is_retained_before_depths_and_resets_each_event(self):
        engine = self.engine()
        elevation = np.full((3, 9), 9.0)
        elevation[1] = [2, 0, 1, 2, 4, 3.5, 4, 6, 9]
        depressions = build_depression_map(
            elevation, minimum_volume_m3=1, pixel_area_m2=1,
        )
        engine.depression_map = add_surface_areas(
            depressions, np.ones(elevation.shape, dtype=np.uint8),
        )
        area = sum(w.catchment_area_m2 for w in engine.depression_map.watersheds)
        rainfall = 0.25 / area * 1000
        for _ in range(2):
            np.testing.assert_array_equal(engine.simulate(rainfall), 0)
            self.assertAlmostEqual(engine.last_simulation.hidden_retained_volume_m3, 0.25)
            self.assertAlmostEqual(engine.last_simulation.retained_volume_m3, 0.25)
        self.assertGreater(float(engine.simulate(1000).max()), 0)
        self.assertEqual(engine.last_simulation.hidden_retained_volume_m3, 0.5)
        np.testing.assert_array_equal(engine.simulate(0), 0)
        self.assertEqual(engine.last_simulation.hidden_retained_volume_m3, 0)


if __name__ == "__main__":
    unittest.main()
