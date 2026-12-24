import sys
import warnings
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.enums import ColorInterp
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import Window
from shapely.geometry import LineString, Point, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preprocess.culverts import burn_culverts
from preprocess.dem import cut_path, write_dem
from preprocess.elevation import merge_terrain_surface
from preprocess.fvm_soil import read_soil
from preprocess.geodanmark import read_buildings, read_roads
from preprocess.inputs import build_inputs
from preprocess.orthophoto_paved import classify_paved, read_paved_layer, write_paved_layer
from preprocess.plandata_sewer import BUILT_PLANNED, read_sewered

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


def soil_strip(column):
    return box(500000 + 10 * column, 6299900, 500010 + 10 * column, 6300000)


def label_at(soil, x):
    return soil.loc[soil.contains(Point(x, 6299955)), "soil_class"].item()


def test_soil_maps_jb_to_hydrologic_soil_groups(tmp_path):
    path = tmp_path / "soil.gpkg"
    codes = [1, 3, 5, 7, 8, 9, 11]
    write_layer(path, JB_kode=codes, geometry=[soil_strip(i) for i in range(len(codes))])

    soil = read_soil(path, (500000, 6299900, 500070, 6300000), UTM)
    assert [label_at(soil, 500005 + 10 * i) for i in range(len(codes))] == ["A", "B", "B", "C", "C", "D", "D"]


def test_soil_gaps_take_the_nearest_mapped_soil(tmp_path):
    path = tmp_path / "soil.gpkg"
    write_layer(path, JB_kode=[1, 11], geometry=[soil_strip(0), soil_strip(5)])
    bounds = (500020, 6299900, 500040, 6300000)

    soil = read_soil(path, bounds, UTM)

    assert [label_at(soil, x) for x in (500025, 500035)] == ["A", "D"]
    assert soil.union_all().contains(box(*bounds).buffer(-0.1))
    assert soil.area.sum() == soil.union_all().area


def test_soil_polygons_are_cut_into_tiles(tmp_path):
    path = tmp_path / "soil.gpkg"
    bounds = (500000, 6299000, 501000, 6300000)
    write_layer(path, JB_kode=[1], geometry=[box(*bounds)])

    soil = read_soil(path, bounds, UTM)

    assert soil.area.max() == 200 * 200
    assert soil.union_all().contains(box(*bounds).buffer(-0.1))


def test_soil_accepts_a_custom_class_table(tmp_path):
    path = tmp_path / "soil.gpkg"
    write_layer(path, JB_kode=[1, 2], geometry=[soil_strip(1), soil_strip(2)])
    soil = read_soil(path, BOUNDS, UTM, {1: "coarse sand", 2: "fine sand"})
    assert sorted(soil["soil_class"].unique()) == ["coarse sand", "fine sand"]


@pytest.mark.parametrize(
    ("values", "message"), [([10], r"\[10\]"), ([1.5], "integers"), ([None], "integers")],
)
def test_soil_rejects_unmapped_and_non_integer_codes(tmp_path, values, message):
    path = tmp_path / "soil.gpkg"
    write_layer(path, JB_kode=values, geometry=[square(15, 15)])
    with pytest.raises(ValueError, match=message):
        read_soil(path, BOUNDS, UTM)


def test_sewered_keeps_served_types_and_warns_on_overlap(tmp_path):
    path = tmp_path / "sewer.gpkg"
    write_layer(
        path, type1201a=[1, 2, 3, 4, 5, 6], objekt_id=range(6),
        geometry=[square(12, 12), square(14, 12), square(12, 12, 1), square(16, 12),
                  square(18, 12), square(20, 12)],
    )
    with pytest.warns(UserWarning, match="overlap on 1 m"):
        sewered = read_sewered(path, BOUNDS, UTM)
    assert len(sewered) == 3
    assert list(sewered.columns) == ["geometry"]


def test_sewered_includes_only_the_listed_planned_catchments(tmp_path):
    path = tmp_path / "sewer.gpkg"
    write_layer(path, type1201a=[5, 5], type1201b=[2, 2], objekt_id=[next(iter(BUILT_PLANNED)), 1],
                geometry=[square(12, 12), square(16, 12)])

    sewered = read_sewered(path, BOUNDS, UTM)

    assert len(sewered) == 1
    assert sewered.geometry.iloc[0].equals(square(12, 12))


@pytest.mark.parametrize("as_stored", [lambda listed: listed + 1, str])
def test_sewered_rejects_a_file_without_a_listed_catchment_of_the_area(tmp_path, as_stored):
    listed, (x, y) = next(iter(BUILT_PLANNED.items()))
    area = box(x - 10, y - 10, x + 10, y + 10)
    path = tmp_path / "sewer.gpkg"
    write_layer(path, type1201a=[5], objekt_id=[as_stored(listed)], geometry=[area])
    with pytest.raises(ValueError, match=str(listed)):
        read_sewered(path, area.bounds, UTM)


def test_sewered_without_overlap_does_not_warn(tmp_path):
    path = tmp_path / "sewer.gpkg"
    write_layer(path, type1201a=[1, 3], objekt_id=[1, 2], geometry=[square(12, 12), square(16, 12)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(read_sewered(path, BOUNDS, UTM)) == 1


@pytest.mark.parametrize("value", [7, 1.0])
def test_sewered_rejects_unknown_or_non_integer_types(tmp_path, value):
    path = tmp_path / "sewer.gpkg"
    write_layer(path, type1201a=[value], objekt_id=[1], geometry=[square(15, 15)])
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
        land, "dhmlinje", brugesHer=["Generel"],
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
    assert cut_path(output).exists() == burn
    if burn:
        with rasterio.open(cut_path(output)) as cut:
            np.testing.assert_array_equal(cut.read(1), merge_terrain_surface(terrain, surface, land, window=window) - expected)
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
    write_layer(soil, JB_kode=[1], geometry=[soil_strip(1)])
    write_layer(sewers, type1201a=[1], objekt_id=[1], geometry=[square(12, 12)])
    sources = {"terrain": terrain, "surface": surface, "geodanmark": land}

    inputs = build_inputs(BOUNDS, tmp_path / "dem.tif", **sources, soil=soil, sewers=sewers)

    with rasterio.open(inputs.terrain) as dem:
        assert dem.shape == (20, 20)
    assert len(inputs.buildings) == 1
    assert inputs.roads["width_m"].tolist() == [5.0]
    assert set(inputs.soil["soil_class"]) == {"A"}
    assert len(inputs.sewered) == 1
    bare = build_inputs(BOUNDS, tmp_path / "bare.tif", **sources)
    assert bare.soil is None and bare.sewered is None and bare.paved is None


def test_paved_layer_is_written_once_and_read_per_area(tmp_path, paved_scene):
    orthophoto, land = paved_scene
    layer = tmp_path / "paved.gpkg"

    write_paved_layer(orthophoto, land, layer, cell_size_m=1.0)

    np.testing.assert_array_equal(
        paved_cells(read_paved_layer(layer, BOUNDS, UTM)), paved_cells(classify_paved(orthophoto, land, 1.0)[0]),
    )
    for outside in ((500010, 6299970, 500041, 6299990), (400000, 6200000, 400010, 6200010)):
        with pytest.raises(ValueError, match="not classified"):
            read_paved_layer(layer, outside, UTM)
    with pytest.raises(FileExistsError):
        write_paved_layer(orthophoto, land, layer, cell_size_m=1.0)


def test_build_inputs_reads_paved_from_the_written_layer(tmp_path, dem_inputs):
    terrain, surface, land = dem_inputs
    write_layer(
        land, "vejmidte", vejkategori=["Lille vej"], geometry=[LineString([(500012, 6299980), (500028, 6299980)])],
    )
    write_paved_layers(land, lavbebyggelse=[cell_box(0, SIZE, 0, SIZE)])
    cells = np.tile(np.array(GRASS, dtype=np.uint8), (SIZE, SIZE, 1))
    cells[20:25, 20:25] = ASPHALT
    orthophoto = write_orthophoto(tmp_path / "orthophoto.tif", cells)
    layer = tmp_path / "paved.gpkg"
    write_paved_layer(orthophoto, land, layer, cell_size_m=1.0)

    inputs = build_inputs(BOUNDS, tmp_path / "dem.tif", terrain=terrain, surface=surface, geodanmark=land, paved=layer)

    expected = np.zeros((20, 20), dtype=bool)
    expected[10:15, 10:15] = True
    expected[[10, 10, 14, 14], [10, 14, 10, 14]] = False
    np.testing.assert_array_equal(paved_cells(inputs.paved), expected)


# Orthophoto adapter: a 1 m cell is 4 x 4 pixels of 0.25 m; colours are uniform per cell.

PIXELS_PER_CELL = 4
GRASS, ASPHALT, SAND = (80, 110, 70, 160), (100, 105, 110, 90), (200, 180, 150, 170)  # red, green, blue, NIR
PAVED_LAYERS = {
    "lavbebyggelse": "polygon", "erhverv": "polygon", "tekniskareal": "polygon", "omraadepolygon": "polygon",
    "soe": "polygon", "skov": "polygon", "kratbevoksning": "polygon", "hede": "polygon", "vaadomraade": "polygon",
    "jernbane": "line",
}


def cell_box(row_start, row_stop, col_start, col_stop):
    """Cells [row_start, row_stop) x [col_start, col_stop) of TRANSFORM as one polygon."""
    left, top = TRANSFORM * (col_start, row_start)
    right, bottom = TRANSFORM * (col_stop, row_stop)
    return box(left, bottom, right, top)


def write_orthophoto(path, cells, *, count=4, crs=UTM):
    pixels = np.repeat(np.repeat(cells, PIXELS_PER_CELL, 0), PIXELS_PER_CELL, 1).transpose(2, 0, 1)[:count]
    transform = TRANSFORM * TRANSFORM.scale(1 / PIXELS_PER_CELL)
    with rasterio.open(
        path, "w", driver="GTiff", width=pixels.shape[2], height=pixels.shape[1], count=count, dtype="uint8",
        crs=crs, transform=transform, tiled=True, blockxsize=16, blockysize=16,
    ) as image:
        image.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.undefined][:count]
        image.write(pixels.astype(np.uint8))
    return path


def write_paved_layers(path, **layers):
    """Every layer the adapter reads; those not given hold one feature far outside the study area."""
    far = box(400000, 6200000, 400001, 6200001)
    for name, kind in PAVED_LAYERS.items():
        default = [LineString(far.exterior.coords[:2])] if kind == "line" else [far]
        write_layer(path, name, geometry=layers.get(name, default))
    return path


def paved_cells(frame):
    """The adapter's polygons on the BOUNDS cell grid."""
    left, _, _, top = BOUNDS
    if frame.empty:
        return np.zeros((20, 20), dtype=bool)
    return rasterize(
        ((geometry, 1) for geometry in frame.geometry), out_shape=(20, 20),
        transform=from_origin(left, top, 1, 1), dtype="uint8",
    ).astype(bool)


@pytest.fixture
def paved_scene(tmp_path):
    cells = np.tile(np.array(GRASS, dtype=np.uint8), (SIZE, SIZE, 1))
    cells[12:18, 12:18] = ASPHALT  # block A, partly under woods
    cells[20:26, 12:18] = SAND
    cells[20:25, 20:28] = ASPHALT  # block B, only partly built-up
    cells[27, 13] = ASPHALT  # a single cell, removed by the majority filter
    land = write_paved_layers(
        tmp_path / "geodanmark.gpkg",
        lavbebyggelse=[cell_box(0, SIZE, 0, 24)], skov=[cell_box(12, 15, 15, 18)],
    )
    return write_orthophoto(tmp_path / "orthophoto.tif", cells), land


def test_paved_needs_grey_low_nir_majority_built_up_and_no_woods(paved_scene):
    orthophoto, land = paved_scene
    expected = np.zeros((SIZE, SIZE), dtype=bool)
    expected[12:18, 12:18] = True
    expected[[12, 12, 17, 17], [12, 17, 12, 17]] = False  # corners have 4 of 9 votes
    expected[12:15, 15:18] = False  # woods
    expected[20:25, 20:24] = True  # built-up stops at column 24
    expected[[20, 24], [20, 20]] = False

    paved, extent = classify_paved(orthophoto, land, 1.0)

    assert extent.geometry.iloc[0].equals(cell_box(0, SIZE, 0, SIZE))
    assert paved.crs == UTM and list(paved.columns) == ["geometry"]
    assert paved.is_valid.all() and paved.geom_type.eq("Polygon").all()
    np.testing.assert_array_equal(paved_cells(paved), expected[10:30, 10:30])


def test_paved_tiles_join_without_seams(paved_scene):
    whole = paved_cells(classify_paved(*paved_scene, 1.0)[0])
    for block, tile in ((7, 3), (3, 3), (6, 2)):
        with (
            patch("preprocess.orthophoto_paved.BLOCK_CELLS", block),
            patch("preprocess.orthophoto_paved.TILE_CELLS", tile),
        ):
            paved = classify_paved(*paved_scene, 1.0)[0]
        np.testing.assert_array_equal(paved_cells(paved), whole)
        assert (paved.bounds.maxx - paved.bounds.minx).max() <= tile


def test_paved_excludes_the_railway_bed(tmp_path):
    cells = np.tile(np.array(ASPHALT, dtype=np.uint8), (SIZE, SIZE, 1))
    orthophoto = write_orthophoto(tmp_path / "orthophoto.tif", cells)
    land = write_paved_layers(
        tmp_path / "geodanmark.gpkg", erhverv=[cell_box(0, SIZE, 0, SIZE)],
        jernbane=[LineString([(500020, 6299960), (500020, 6300000)])],
    )
    expected = np.ones((20, 20), dtype=bool)
    expected[:, 6:14] = False  # cell centres within 4 m of x = 500020

    np.testing.assert_array_equal(paved_cells(classify_paved(orthophoto, land, 1.0)[0]), expected)


def test_paved_rejects_a_cell_size_off_the_pixel_grid(paved_scene):
    with pytest.raises(ValueError, match="whole number"):
        classify_paved(*paved_scene, 0.3)


@pytest.mark.parametrize(("count", "crs", "message"), [(3, UTM, "four uint8 bands"), (4, None, "projected CRS")])
def test_paved_rejects_an_image_without_near_infrared_or_projection(tmp_path, count, crs, message):
    orthophoto = write_orthophoto(tmp_path / "image.tif", np.zeros((SIZE, SIZE, 4), np.uint8), count=count, crs=crs)
    land = write_paved_layers(tmp_path / "geodanmark.gpkg")
    with pytest.raises(ValueError, match=message):
        classify_paved(orthophoto, land, 1.0)
