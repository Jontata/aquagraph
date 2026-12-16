import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.windows import Window
from shapely.geometry import LineString, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preprocess.culverts import burn_culverts
from preprocess.dem import write_dem
from preprocess.elevation import merge_terrain_surface
from preprocess.fvm_soil import read_soil
from preprocess.geodanmark import read_buildings, read_roads
from preprocess.inputs import build_inputs
from preprocess.plandata_sewer import read_sewered

from aquagraph.inputs import LandscapeInputs

UTM = CRS.from_epsg(25832)
TRANSFORM = from_origin(500000, 6300000, 1, 1)
SIZE = 40
BOUNDS = (500010, 6299970, 500030, 6299990)


def square(col, row, size=2):
    x, y = TRANSFORM * (col, row)
    return box(x, y - size, x + size, y)


def write_layer(path, layer=None, crs=UTM, **frame):
    geometry = frame.pop("geometry")
    gpd.GeoDataFrame(frame, geometry=geometry, crs=crs).to_file(path, layer=layer, driver="GPKG")


def write_raster(path, values):
    with rasterio.open(
        path, "w", driver="GTiff", width=SIZE, height=SIZE, count=1, dtype="float32",
        crs=UTM, transform=TRANSFORM, nodata=-9999, tiled=True, blockxsize=16, blockysize=16,
    ) as raster:
        raster.write(values.astype(np.float32), 1)
    return path


def test_buildings_are_clipped_and_reprojected(tmp_path):
    path = tmp_path / "geodanmark.gpkg"
    source = gpd.GeoDataFrame(geometry=[square(15, 15), square(0, 0)], crs=UTM).to_crs(25833)
    source.to_file(path, layer="bygning", driver="GPKG")

    buildings = read_buildings(path, BOUNDS, UTM)

    assert buildings.crs == UTM
    assert list(buildings.columns) == ["geometry"]
    assert len(buildings) == 1
    assert buildings.geometry.iloc[0].equals_exact(square(15, 15), 1e-6)


def test_roads_get_full_widths_drop_fictitious_and_keep_buffer_margin(tmp_path):
    path = tmp_path / "geodanmark.gpkg"
    near = LineString([(500006, 6299980), (500006, 6299975)])
    write_layer(
        path, "vejmidte", vejkategori=["Hovedrute", "Fiktiv", "Mindre sti", "Lille vej"],
        geometry=[
            LineString([(500012, 6299980), (500028, 6299980)]),
            LineString([(500012, 6299985), (500028, 6299985)]),
            near,
            LineString([(500100, 6299900), (500101, 6299900)]),
        ],
    )

    roads = read_roads(path, BOUNDS, UTM)

    assert roads["width_m"].tolist() == [8.7, 1.8]
    assert roads.geometry.iloc[1].equals(near)


def test_unmapped_road_category_raises(tmp_path):
    path = tmp_path / "geodanmark.gpkg"
    write_layer(
        path, "vejmidte", vejkategori=["Motorvej"],
        geometry=[LineString([(500012, 6299980), (500028, 6299980)])],
    )
    with pytest.raises(ValueError, match="Motorvej"):
        read_roads(path, BOUNDS, UTM)


def test_soil_maps_jb_to_hydrologic_soil_groups(tmp_path):
    path = tmp_path / "soil.gpkg"
    codes = [1, 3, 5, 7, 8, 9, 11]
    write_layer(path, JB_nr=codes, geometry=[square(12 + i, 12 + i) for i in range(len(codes))])

    labels = read_soil(path, BOUNDS, UTM)["soil_class"].tolist()
    assert labels == ["A", "B", "B", "C", "C", "D", "D"]


def test_soil_accepts_a_custom_class_table(tmp_path):
    path = tmp_path / "soil.gpkg"
    write_layer(path, JB_nr=[1, 2], geometry=[square(12, 12), square(15, 15)])
    soil = read_soil(path, BOUNDS, UTM, {1: "coarse sand", 2: "fine sand"})
    assert soil["soil_class"].tolist() == ["coarse sand", "fine sand"]


@pytest.mark.parametrize(
    ("values", "message"), [([10], r"\[10\]"), ([1.5], "integers"), ([None], "integers")],
)
def test_soil_rejects_unmapped_and_non_integer_codes(tmp_path, values, message):
    path = tmp_path / "soil.gpkg"
    write_layer(path, JB_nr=values, geometry=[square(15, 15)])
    with pytest.raises(ValueError, match=message):
        read_soil(path, BOUNDS, UTM)


def test_sewered_keeps_served_types_and_warns_on_overlap(tmp_path):
    path = tmp_path / "sewer.gpkg"
    write_layer(
        path, type1201a=[1, 2, 3, 4, 5, 6],
        geometry=[square(12, 12), square(14, 12), square(12, 12, 1), square(16, 12),
                  square(18, 12), square(20, 12)],
    )
    with pytest.warns(UserWarning, match="overlap on 1 m"):
        sewered = read_sewered(path, BOUNDS, UTM)
    assert len(sewered) == 3
    assert list(sewered.columns) == ["geometry"]


def test_sewered_without_overlap_does_not_warn(tmp_path):
    path = tmp_path / "sewer.gpkg"
    write_layer(path, type1201a=[1, 3], geometry=[square(12, 12), square(16, 12)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(read_sewered(path, BOUNDS, UTM)) == 1


@pytest.mark.parametrize("value", [7, 1.0])
def test_sewered_rejects_unknown_or_non_integer_types(tmp_path, value):
    path = tmp_path / "sewer.gpkg"
    write_layer(path, type1201a=[value], geometry=[square(15, 15)])
    with pytest.raises(ValueError, match="type1201a"):
        read_sewered(path, BOUNDS, UTM)


@pytest.fixture
def dem_inputs(tmp_path):
    terrain = np.add.outer(np.arange(SIZE), np.arange(SIZE)) / 4 + 10
    terrain[30, 30] = -9999
    surface = terrain + 6
    land = tmp_path / "geodanmark.gpkg"
    write_layer(land, "bygning", geometry=[square(14, 14, 4)])
    write_layer(
        land, "dhmlinje",
        geometry=[LineString([(*(TRANSFORM * (11.5, 25.5)), 1), (*(TRANSFORM * (28.5, 25.5)), 2)])],
    )
    return (
        write_raster(tmp_path / "terrain.tif", terrain),
        write_raster(tmp_path / "surface.tif", surface),
        land,
    )


@pytest.mark.parametrize("burn", [True, False])
def test_dem_equals_core_merge_then_burn_on_the_window(tmp_path, dem_inputs, burn):
    terrain, surface, land = dem_inputs
    output = tmp_path / "dem.tif"

    write_dem(terrain, surface, land, output, bounds=BOUNDS, burn_culverts=burn)

    window = Window(10, 10, 20, 20)
    expected = merge_terrain_surface(terrain, surface, land, window=window)
    with rasterio.open(terrain) as source:
        transform = source.window_transform(window)
    if burn:
        burn_culverts(expected, land, transform=transform, crs=UTM)
    assert np.any(expected != merge_terrain_surface(terrain, surface, land, window=window)) == burn
    with rasterio.open(output) as dem:
        assert dem.profile["tiled"] and np.isnan(dem.nodata) and dem.transform == transform
        np.testing.assert_array_equal(dem.read(1), expected)
    LandscapeInputs(output, gpd.GeoDataFrame(geometry=[], crs=UTM),
                    gpd.GeoDataFrame({"width_m": []}, geometry=[], crs=UTM))


def test_dem_without_bounds_keeps_nodata(tmp_path, dem_inputs):
    output = tmp_path / "dem.tif"
    write_dem(*dem_inputs, output)
    with rasterio.open(output) as dem:
        values = dem.read(1)
    assert values.shape == (SIZE, SIZE)
    assert np.isnan(values[30, 30]) and np.isfinite(values).sum() == SIZE * SIZE - 1


def test_dem_requires_culvert_layer_unless_skipped(tmp_path, dem_inputs):
    terrain, surface, _ = dem_inputs
    land = tmp_path / "no_culverts.gpkg"
    write_layer(land, "bygning", geometry=[square(14, 14, 4)])
    with pytest.raises(ValueError, match="dhmlinje"):
        write_dem(terrain, surface, land, tmp_path / "dem.tif")
    write_dem(terrain, surface, land, tmp_path / "dem.tif", burn_culverts=False)


def test_dem_refuses_to_overwrite(tmp_path, dem_inputs):
    output = tmp_path / "dem.tif"
    output.touch()
    with pytest.raises(FileExistsError):
        write_dem(*dem_inputs, output)


def test_build_inputs_pairs_the_dem_with_every_layer(tmp_path, dem_inputs):
    terrain, surface, land = dem_inputs
    write_layer(
        land, "vejmidte", vejkategori=["Lille vej"],
        geometry=[LineString([(500012, 6299980), (500028, 6299980)])],
    )
    soil, sewers = tmp_path / "soil.gpkg", tmp_path / "sewer.gpkg"
    write_layer(soil, JB_nr=[1], geometry=[square(12, 12)])
    write_layer(sewers, type1201a=[1], geometry=[square(12, 12)])
    sources = {"terrain": terrain, "surface": surface, "geodanmark": land}

    inputs = build_inputs(BOUNDS, tmp_path / "dem.tif", **sources, soil=soil, sewers=sewers)

    with rasterio.open(inputs.terrain) as dem:
        assert dem.shape == (20, 20)
    assert len(inputs.buildings) == 1
    assert inputs.roads["width_m"].tolist() == [5.0]
    assert inputs.soil["soil_class"].tolist() == ["A"]
    assert len(inputs.sewered) == 1
    bare = build_inputs(BOUNDS, tmp_path / "bare.tif", **sources)
    assert bare.soil is None and bare.sewered is None
