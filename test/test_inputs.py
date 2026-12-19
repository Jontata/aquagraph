import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, Polygon

from aquagraph.inputs import LandscapeInputs

CRS = "EPSG:25832"
SIZE = 32
SQUARE = Polygon([(500000, 6299990), (500004, 6299990), (500004, 6299994), (500000, 6299994)])
BOWTIE = Polygon([(500000, 6299990), (500004, 6299994), (500004, 6299990), (500000, 6299994)])
ROAD = LineString([(500000, 6299992), (500010, 6299992)])


class LandscapeInputsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.terrain = self.write_terrain("terrain.tif")

    def write_terrain(self, name, *, crs=CRS, nodata=-9999.0, tiled=True, count=1):
        path = self.root / name
        profile = {
            "driver": "GTiff", "width": SIZE, "height": SIZE, "count": count, "dtype": "float32",
            "crs": crs, "transform": from_origin(500000, 6300000, 0.4, 0.4), "nodata": nodata,
        }
        if tiled:
            profile.update(tiled=True, blockxsize=16, blockysize=16)
        with rasterio.open(path, "w", **profile) as raster:
            raster.write(np.zeros((count, SIZE, SIZE), dtype=np.float32))
        return path

    def layers(self, **overrides):
        layers = {
            "terrain": self.terrain,
            "buildings": gpd.GeoDataFrame(geometry=[SQUARE], crs=CRS),
            "roads": gpd.GeoDataFrame({"width_m": [5.0]}, geometry=[ROAD], crs=CRS),
            "soil": gpd.GeoDataFrame({"soil_class": ["A"]}, geometry=[SQUARE], crs=CRS),
            "sewered": gpd.GeoDataFrame(geometry=[SQUARE], crs=CRS),
            "paved": gpd.GeoDataFrame(geometry=[SQUARE], crs=CRS),
        }
        layers.update(overrides)
        return layers

    def assert_rejected(self, message, **overrides):
        with self.assertRaisesRegex(ValueError, message):
            LandscapeInputs(**self.layers(**overrides))

    def test_accepts_valid_inputs_without_copying_frames(self):
        layers = self.layers()
        inputs = LandscapeInputs(**layers)
        self.assertEqual(inputs.terrain, self.terrain)
        for name in ("buildings", "roads", "soil", "sewered", "paved"):
            self.assertIs(getattr(inputs, name), layers[name])

    def test_soil_sewered_and_paved_are_optional(self):
        inputs = LandscapeInputs(**self.layers(soil=None, sewered=None, paved=None))
        self.assertIsNone(inputs.soil)
        self.assertIsNone(inputs.sewered)
        self.assertIsNone(inputs.paved)

    def test_accepts_empty_layers(self):
        LandscapeInputs(**self.layers(
            buildings=gpd.GeoDataFrame(geometry=[], crs=CRS),
            roads=gpd.GeoDataFrame({"width_m": []}, geometry=[], crs=CRS),
            soil=gpd.GeoDataFrame({"soil_class": []}, geometry=[], crs=CRS),
        ))

    def test_rejects_unusable_terrain(self):
        cases = {
            "cannot open": self.root / "missing.tif",
            "projected CRS": self.write_terrain("geographic.tif", crs="EPSG:4326"),
            "nodata": self.write_terrain("no_nodata.tif", nodata=None),
            "tiled GeoTIFF": self.write_terrain("striped.tif", tiled=False),
            "one band": self.write_terrain("two_bands.tif", count=2),
        }
        for message, terrain in cases.items():
            with self.subTest(message):
                self.assert_rejected(message, terrain=terrain)

    def test_rejects_bad_layer_frames_and_geometries(self):
        for name in ("buildings", "roads", "soil", "sewered", "paved"):
            frame = self.layers()[name]
            allowed = "must be LineString" if name == "roads" else "must be Polygon"
            other_shape = SQUARE if name == "roads" else ROAD

            def geometries(*shapes):
                return frame.set_geometry(gpd.GeoSeries(list(shapes), crs=CRS))

            cases = [
                ("expected a GeoDataFrame", frame.drop(columns="geometry")),
                ("CRS must equal", frame.set_crs(None, allow_override=True)),
                ("CRS must equal", frame.set_crs("EPSG:25833", allow_override=True)),
                ("present and nonempty", geometries(None)),
                ("present and nonempty", geometries(Polygon())),
                (allowed, geometries(other_shape)),
                (allowed, geometries(Point(500000, 6299990))),
            ]
            if name != "roads":
                cases.append(("must be valid", geometries(BOWTIE)))
            for message, bad in cases:
                with self.subTest(layer=name, case=message):
                    self.assert_rejected(f"{name}: .*{message}", **{name: bad})

    def test_rejects_bad_road_widths(self):
        cases = [
            ("missing required columns", gpd.GeoDataFrame(geometry=[ROAD], crs=CRS)),
            ("must be numeric", gpd.GeoDataFrame({"width_m": ["5"]}, geometry=[ROAD], crs=CRS)),
            ("must be numeric", gpd.GeoDataFrame({"width_m": [True]}, geometry=[ROAD], crs=CRS)),
        ]
        for width in (0.0, -1.0, np.nan, np.inf):
            cases.append((
                "greater than 0", gpd.GeoDataFrame({"width_m": [width]}, geometry=[ROAD], crs=CRS),
            ))
        for index, (message, roads) in enumerate(cases):
            with self.subTest(message, case=index):
                self.assert_rejected(f"roads: .*{message}", roads=roads)

    def test_accepts_any_nonempty_soil_class_label(self):
        soil = gpd.GeoDataFrame({"soil_class": ["coarse sand"]}, geometry=[SQUARE], crs=CRS)
        self.assertIs(LandscapeInputs(**self.layers(soil=soil)).soil, soil)

    def test_rejects_bad_soil_classes(self):
        cases = [("missing required columns", gpd.GeoDataFrame(geometry=[SQUARE], crs=CRS))]
        for label in ("", None, 1):
            soil = gpd.GeoDataFrame({"soil_class": [label]}, geometry=[SQUARE], crs=CRS)
            cases.append(("soil_class must be a nonempty string", soil))
        for message, soil in cases:
            with self.subTest(message):
                self.assert_rejected(f"soil: .*{message}", soil=soil)

if __name__ == "__main__":
    unittest.main()
