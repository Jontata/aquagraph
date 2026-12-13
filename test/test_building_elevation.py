import sys
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from create_building_elevation import create_building_elevation
from depression_map.merge_terrain_surface import merge_terrain_surface


class BuildingElevationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.transform = from_origin(544000, 6311000, 1, 1)

    def write_raster(self, name, data, transform=None):
        path = self.root / name
        with rasterio.open(
            path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1],
            count=1, dtype="float32", crs="EPSG:25832",
            transform=transform or self.transform, nodata=-9999,
        ) as target:
            target.write(data.astype(np.float32), 1)
        return path

    def test_buildings_only_preserves_holes_and_nodata(self):
        terrain = np.arange(25, dtype=np.float32).reshape(5, 5)
        terrain[4, 4] = -9999
        surface = terrain + 100
        surface[0, 0] = -9999
        outer = box(544000, 6310997, 544003, 6311000)
        hole = box(544001, 6310998, 544002, 6310999)
        polygon = Polygon(outer.exterior.coords, [hole.exterior.coords])
        buildings_path = self.root / "buildings.gpkg"
        gpd.GeoDataFrame(geometry=[polygon], crs="EPSG:25832").to_crs("EPSG:4326").to_file(
            buildings_path, layer="bygning", driver="GPKG",
        )
        output = self.root / "combined.tif"
        terrain_path = self.write_raster("terrain.tif", terrain)
        surface_path = self.write_raster("surface.tif", surface)
        create_building_elevation(
            terrain_path, surface_path, buildings_path, output,
        )
        expected = terrain.copy()
        expected[:3, :3] = surface[:3, :3]
        expected[1, 1] = terrain[1, 1]
        expected[expected == -9999] = np.nan
        elevation = merge_terrain_surface(str(terrain_path), surface_path, buildings_path)
        np.testing.assert_array_equal(elevation, expected)
        self.assertEqual(elevation.dtype, np.dtype("float32"))
        with rasterio.open(output) as result:
            np.testing.assert_array_equal(result.read(1), expected)
            self.assertEqual(result.transform, self.transform)
            self.assertEqual(result.crs.to_epsg(), 25832)
            self.assertEqual(result.tags()["building_pixels"], "8")
            self.assertEqual(result.tags()["missing_surface_building_pixels"], "1")

    def test_grid_mismatch_rejected_before_output(self):
        data = np.ones((3, 3), dtype=np.float32)
        output = self.root / "combined.tif"
        with self.assertRaisesRegex(ValueError, "same grid"):
            create_building_elevation(
                self.write_raster("terrain.tif", data),
                self.write_raster("surface.tif", data, from_origin(544001, 6311000, 1, 1)),
                self.root / "unused.gpkg", output,
            )
        self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, "same grid"):
            merge_terrain_surface(self.root / "terrain.tif", self.root / "surface.tif", self.root / "unused.gpkg")

    def test_array_crosses_tile_boundary_and_applies_scales(self):
        terrain = np.ones((3, 520), dtype=np.float32)
        surface = np.full_like(terrain, 10)
        terrain_path = self.write_raster("terrain.tif", terrain)
        surface_path = self.write_raster("surface.tif", surface)
        with rasterio.open(terrain_path, "r+") as target:
            target.scales = (2,)
            target.offsets = (3,)
        with rasterio.open(surface_path, "r+") as target:
            target.scales = (3,)
            target.offsets = (4,)
        buildings_path = self.root / "buildings.gpkg"
        gpd.GeoDataFrame(
            geometry=[box(544510, 6310998, 544515, 6311000)], crs="EPSG:25832",
        ).to_file(buildings_path, layer="bygning", driver="GPKG")
        before = set(self.root.iterdir())
        elevation = merge_terrain_surface(terrain_path, surface_path, buildings_path)
        expected = np.full_like(terrain, 5)
        expected[:2, 510:515] = 34
        np.testing.assert_array_equal(elevation, expected)
        self.assertEqual(set(self.root.iterdir()), before)
        with rasterio.open(terrain_path) as source:
            np.testing.assert_array_equal(source.read(1), terrain)
        with rasterio.open(surface_path) as source:
            np.testing.assert_array_equal(source.read(1), surface)

    def test_does_not_overwrite_input(self):
        data = np.ones((3, 3), dtype=np.float32)
        terrain = self.write_raster("terrain.tif", data)
        with self.assertRaisesRegex(ValueError, "overwrite an input"):
            create_building_elevation(terrain, self.root / "surface.tif", self.root / "buildings.gpkg", terrain)
        with rasterio.open(terrain) as source:
            np.testing.assert_array_equal(source.read(1), data)


if __name__ == "__main__":
    unittest.main()
