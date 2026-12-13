import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from aquagraph import Aquagraph
from depression_map.merge_terrain_surface import merge_terrain_surface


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
        self.assertEqual(set(self.root.iterdir()), before)
        cached = engine.depression_map
        with patch("aquagraph.prepare_depression_map", side_effect=AssertionError("Must not rebuild")):
            with self.assertRaises(NotImplementedError):
                engine.simulate(52)
        self.assertIs(engine.depression_map, cached)

    def test_optional_volume_changes_retained_groups(self):
        engine = self.engine(mimimum_depression_volume_m3=13)
        self.assertEqual(engine.depression_map.watersheds, ())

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

    def test_invalid_volume_is_rejected_before_io(self):
        for value in (0, -1, np.nan, np.inf):
            with self.subTest(value=value), patch("utils.prepare_depression_map.rasterio.open") as opening:
                with self.assertRaisesRegex(ValueError, "mimimum_depression_volume_m3"):
                    self.engine(mimimum_depression_volume_m3=value)
                opening.assert_not_called()

    def test_temporary_elevation_is_released_and_raster_handles_are_closed(self):
        elevations = []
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

        with (
            patch("utils.prepare_depression_map.merge_terrain_surface", side_effect=track_merge),
            patch("rasterio.open", side_effect=track_open),
        ):
            engine = self.engine()
        self.assertEqual(len(elevations), 1)
        self.assertIsNone(elevations[0]())
        self.assertTrue(readers)
        self.assertTrue(all(reader.closed for reader in readers))
        self.assertFalse(hasattr(engine, "terrain_topography"))
        self.assertFalse(hasattr(engine, "surface_topography"))
        self.assertEqual(len(engine.depression_map.watersheds), 1)
        self.assertEqual(engine.land_cover, self.root / "buildings.gpkg")
        self.assertEqual(engine.soil_properties, self.root / "soil.geojson")


if __name__ == "__main__":
    unittest.main()
