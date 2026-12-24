import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import LineString, MultiLineString, Point, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preprocess.culverts import burn_culverts
from preprocess.dem import cut_path, write_dem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rl_environment"))
from landscape import deck_cuts_m

from aquagraph import Aquagraph
from aquagraph.inputs import LandscapeInputs

CRS_UTM = CRS.from_epsg(25832)
TRANSFORM = from_origin(500000, 6300000, 1, 1)
ROOF = box(500000, 6299999, 500001, 6300000)


def grid_line(*vertices):
    return LineString([(*(TRANSFORM * (col, row)), z) for col, row, z in vertices])


def write_culverts(path, lines, *, layer_crs=CRS_UTM, reproject_to=None, layer="dhmlinje", **columns):
    columns.setdefault("brugesHer", ["Generel"] * len(lines))
    frame = gpd.GeoDataFrame(columns, geometry=lines, crs=layer_crs)
    if reproject_to is not None:
        frame = frame.to_crs(reproject_to)
    frame.to_file(path, layer=layer, driver="GPKG")


def burn(elevation, path):
    return burn_culverts(elevation, path, transform=TRANSFORM, crs=CRS_UTM)


def test_burn_cuts_a_two_cell_groove_at_interpolated_heights(tmp_path):
    elevation = np.full((6, 7), 20, dtype=np.float32)
    elevation[:, 3] = [1, 2, 15, 15, 5, 6]
    expected = elevation.copy()
    expected[:, 2:4] = np.minimum(expected[:, 2:4], np.arange(1, 7)[:, None])
    path = tmp_path / "land.gpkg"
    write_culverts(path, [grid_line((3, 0.5, 1), (3, 5.5, 6))])

    assert burn(elevation, path) == 1
    np.testing.assert_array_equal(elevation, expected)


def test_burn_diagonal_groove_stays_connected(tmp_path):
    elevation = np.full((6, 6), 10, dtype=np.float32)
    path = tmp_path / "land.gpkg"
    write_culverts(path, [grid_line((0.5, 0.52, 2), (5.5, 5.52, 2))])

    assert burn(elevation, path) == 1
    expected = np.eye(6, dtype=bool) | np.eye(6, k=1, dtype=bool) | np.eye(6, k=-1, dtype=bool)
    np.testing.assert_array_equal(elevation == 2, expected)


def test_burn_keeps_lower_terrain(tmp_path):
    elevation = np.full((3, 5), 2, dtype=np.float32)
    path = tmp_path / "land.gpkg"
    write_culverts(path, [grid_line((0.5, 1.5, 4), (4.5, 1.5, 6))])

    assert burn(elevation, path) == 1
    np.testing.assert_array_equal(elevation, 2)


def test_burn_skips_outside_lines_and_preserves_nodata(tmp_path):
    elevation = np.full((3, 5), 9, dtype=np.float32)
    elevation[1, 2] = np.nan
    path = tmp_path / "land.gpkg"
    crossing = grid_line((-2, 1, 3), (3, 1, 3))
    outside = grid_line((5.5, 1, 0), (6.5, 1, 0))
    write_culverts(path, [crossing, outside])

    assert burn(elevation, path) == 1
    np.testing.assert_array_equal(elevation[:2], [[3, 3, 3, 3, 9], [3, 3, np.nan, 3, 9]])
    np.testing.assert_array_equal(elevation[2], 9)


def test_burn_reprojects_multipart_lines_and_uses_each_vertex(tmp_path):
    elevation = np.full((5, 6), 9, dtype=np.float32)
    path = tmp_path / "land.gpkg"
    first = grid_line((0, 1, 1), (2, 1, 5), (4, 1, 7))
    second = grid_line((1, 1, 2), (1, 5, 2))
    write_culverts(path, [MultiLineString([first, second])], reproject_to=4326)

    assert burn(elevation, path) == 1
    np.testing.assert_allclose(elevation[:2], [[2, 2, 5, 6.5, 7, 9]] * 2, atol=1e-5)
    np.testing.assert_array_equal(elevation[2:, :2], 2)
    np.testing.assert_array_equal(elevation[2:, 2:], 9)


def test_burn_accepts_an_empty_layer(tmp_path):
    path = tmp_path / "land.gpkg"
    write_culverts(path, [])
    elevation = np.full((3, 5), 9, dtype=np.float32)

    assert burn(elevation, path) == 0
    np.testing.assert_array_equal(elevation, 9)


def test_burn_skips_sea_level_objects(tmp_path):
    path = tmp_path / "land.gpkg"
    write_culverts(path, [grid_line((0.5, 1, 1), (4.5, 1, 1))], brugesHer=["Havstigning"])
    elevation = np.full((3, 5), 9, dtype=np.float32)

    assert burn(elevation, path) == 0
    np.testing.assert_array_equal(elevation, 9)


@pytest.mark.parametrize(("columns", "message"), [
    ({"brugesHer": ["Ukendt"]}, "unmapped brugesHer"),
    ({"brugesHer": [None]}, "unmapped brugesHer"),
    ({"kote": [1.5]}, "kote height overrides"),
])
def test_burn_rejects_unsupported_attributes(tmp_path, columns, message):
    path = tmp_path / "land.gpkg"
    write_culverts(path, [grid_line((0.5, 1, 1), (4.5, 1, 1))], **columns)
    with pytest.raises(ValueError, match=f"dhmlinje.*{message}"):
        burn(np.full((3, 5), 9, dtype=np.float32), path)


def test_burn_requires_the_use_column(tmp_path):
    path = tmp_path / "land.gpkg"
    gpd.GeoDataFrame(geometry=[grid_line((0.5, 1, 1), (4.5, 1, 1))], crs=CRS_UTM).to_file(
        path, layer="dhmlinje", driver="GPKG")
    with pytest.raises(ValueError, match="dhmlinje.*brugesHer"):
        burn(np.full((3, 5), 9, dtype=np.float32), path)


@pytest.mark.parametrize(("geometry", "message"), [
    (LineString([(500000.5, 6299999.5), (500002.5, 6299999.5)]), "finite Z"),
    (LineString(), "valid, nonempty lines"),
    (None, "valid, nonempty lines"),
    (grid_line((0.5, 0.5, 1), (0.5, 0.5, 2)), "valid, nonempty lines"),
    (Point(500001.5, 6299999.5, 1), "valid, nonempty lines"),
])
def test_burn_rejects_bad_geometry(tmp_path, geometry, message):
    path = tmp_path / "land.gpkg"
    write_culverts(path, [geometry])
    with pytest.raises(ValueError, match=f"dhmlinje.*{message}"):
        burn(np.full((3, 5), 9, dtype=np.float32), path)


def test_burn_requires_a_layer_crs(tmp_path):
    path = tmp_path / "land.gpkg"
    with pytest.warns(UserWarning, match="crs"):
        write_culverts(path, [grid_line((0.5, 0.5, 1), (2.5, 0.5, 2))], layer_crs=None)
    with pytest.raises(ValueError, match="dhmlinje.*CRS"):
        burn(np.full((3, 5), 9, dtype=np.float32), path)


def stream_under_bridge():
    """A stream along row 3 (bed 1, banks 3, land 5) dammed by a bridge deck at columns 4 and 5."""
    elevation = np.full((8, 10), 5, dtype=np.float32)
    elevation[[2, 4]] = 3
    elevation[3] = 1
    elevation[:, 4:6] = 9
    return elevation


def test_horseshoe_carries_the_crossbar_profile_through_the_bridge(tmp_path):
    elevation = stream_under_bridge()
    expected = elevation.copy()
    expected[1:6, 4:6] = np.array([5, 3, 1, 3, 5])[:, None]
    path = tmp_path / "land.gpkg"
    write_culverts(path, [])
    horseshoe = grid_line((2, 1, 7), (8, 1, 7), (8, 6, 7), (2, 6, 7))
    write_culverts(path, [horseshoe], layer="dhmhestesko")

    assert burn(elevation, path) == 1
    np.testing.assert_array_equal(elevation, expected)


def test_horseshoe_profile_is_sampled_before_lines_are_burned(tmp_path):
    elevation = stream_under_bridge()
    path = tmp_path / "land.gpkg"
    write_culverts(path, [grid_line((8, 0.5, 0), (8, 7.5, 0))])
    write_culverts(path, [grid_line((2, 1, 7), (8, 1, 7), (8, 6, 7), (2, 6, 7))], layer="dhmhestesko")

    assert burn(elevation, path) == 2
    np.testing.assert_array_equal(elevation[1:6, 4], [5, 3, 1, 3, 5])


@pytest.mark.parametrize("pixel_m", [0.4, 0.8])
def test_blocked_underpass_is_opened_and_recorded_in_the_cut_grid(tmp_path, pixel_m):
    transform = from_origin(551490, 6305145, pixel_m, pixel_m)
    rows, cols = np.mgrid[0:int(20 / pixel_m), 0:int(30 / pixel_m)] + 0.5
    xs, ys = transform * (cols, rows)
    terrain = np.where((xs > 551500) & (xs < 551510), 18.5, 14.5).astype(np.float32)
    for name in ("terrain", "surface"):
        with rasterio.open(
            tmp_path / f"{name}.tif", "w", driver="GTiff", height=terrain.shape[0], width=terrain.shape[1],
            count=1, dtype="float32", crs=CRS_UTM, transform=transform,
        ) as target:
            target.write(terrain, 1)
    land_cover = tmp_path / "land.gpkg"
    roof = gpd.GeoDataFrame(geometry=[box(551491, 6305127, 551493, 6305129)], crs=CRS_UTM)
    roof.to_file(land_cover, layer="bygning", driver="GPKG")
    write_culverts(land_cover, [])

    write_dem(tmp_path / "terrain.tif", tmp_path / "surface.tif", land_cover, tmp_path / "dem.tif")

    with rasterio.open(tmp_path / "dem.tif") as dem, rasterio.open(cut_path(tmp_path / "dem.tif")) as cut:
        floor, depth = dem.read(1), cut.read(1)
    open_cells = (floor == 14.5) & (xs > 551500) & (xs < 551510)
    assert open_cells.any(axis=0).sum() == ((cols[0] * pixel_m > 10) & (cols[0] * pixel_m < 20)).sum()
    np.testing.assert_array_equal(depth, terrain - floor)
    np.testing.assert_array_equal(depth[open_cells], 4)
    assert not open_cells[np.abs(ys - 6305135) > 3].any()


@pytest.mark.parametrize(("vertices", "message"), [
    (((2, 1, 7), (8, 1, 7), (8, 6, 7)), "4 vertices"),
    (((2, 1, 7), (8, 6, 7), (8, 1, 7), (2, 6, 7)), "simple, nonempty area"),
])
def test_horseshoe_rejects_bad_shapes(tmp_path, vertices, message):
    path = tmp_path / "land.gpkg"
    write_culverts(path, [])
    write_culverts(path, [grid_line(*vertices)], layer="dhmhestesko")
    with pytest.raises(ValueError, match=f"dhmhestesko.*{message}"):
        burn(stream_under_bridge(), path)


@pytest.mark.parametrize(("has_road", "end_z", "is_burned"), [(True, 1, True), (False, 1, False), (True, -999, False)])
def test_stream_over_an_embankment_is_burned_only_near_a_road_with_known_heights(tmp_path, has_road, end_z, is_burned):
    path = tmp_path / "land.gpkg"
    write_culverts(path, [])
    gpd.GeoDataFrame({"vandloebstype": ["Almindelig"]}, geometry=[grid_line((0.5, 3.5, 1), (9.5, 3.5, end_z))],
                     crs=CRS_UTM).to_file(path, layer="vandloebsmidte", driver="GPKG")
    if has_road:
        gpd.GeoDataFrame(geometry=[grid_line((5, 0, 9), (5, 8, 9))], crs=CRS_UTM).to_file(
            path, layer="vejmidte", driver="GPKG")
    elevation = stream_under_bridge()

    assert burn(elevation, path) == is_burned
    np.testing.assert_array_equal(elevation[3, 4:6], [1, 1] if is_burned else [9, 9])


@pytest.fixture
def depression_inputs(tmp_path):
    terrain = np.full((9, 9), 10, dtype=np.float32)
    terrain[2:5, 3:6] = 2
    terrain[6:8, 3:6] = 0
    terrain[8, 3:6] = 1
    for name in ("terrain", "surface"):
        with rasterio.open(
            tmp_path / f"{name}.tif", "w", driver="GTiff", height=9, width=9,
            count=1, dtype="float32", crs=CRS_UTM, transform=TRANSFORM,
        ) as target:
            target.write(terrain, 1)
    land_cover = tmp_path / "land.gpkg"
    gpd.GeoDataFrame(
        geometry=[ROOF], crs=CRS_UTM,
    ).to_file(land_cover, layer="bygning", driver="GPKG")
    return tmp_path / "terrain.tif", tmp_path / "surface.tif", land_cover


def build_inputs(dem):
    return LandscapeInputs(
        dem,
        gpd.GeoDataFrame(geometry=[ROOF], crs=CRS_UTM),
        gpd.GeoDataFrame({"width_m": []}, geometry=[], crs=CRS_UTM),
    )


def test_culvert_drains_upstream_pond_into_downstream_depression(tmp_path, depression_inputs):
    terrain, surface, land_cover = depression_inputs
    write_culverts(land_cover, [grid_line((4.5, 4.5, 2), (4.5, 6.5, 0))])
    write_dem(terrain, surface, land_cover, tmp_path / "unburned.tif", burn_culverts=False)
    write_dem(terrain, surface, land_cover, tmp_path / "burned.tif")

    before = Aquagraph(build_inputs(tmp_path / "unburned.tif")).simulate(160)
    after = Aquagraph(build_inputs(tmp_path / "burned.tif")).simulate(160)
    assert before[3, 4] > 0
    assert after[3, 4] == 0
    assert after[6, 4] > before[6, 4]


def test_deck_cuts_keep_underpass_depths_and_lift_deck_depths(tmp_path):
    floor = np.full((3, 3), 10, dtype=np.float32)
    floor[:, 1] = 6
    cut = np.zeros_like(floor)
    cut[:, 1] = 4
    dem = tmp_path / "dem.tif"
    for path, values in [(dem, floor), (cut_path(dem), cut)]:
        with rasterio.open(path, "w", driver="GTiff", height=3, width=3, count=1, dtype="float32",
                           crs=CRS_UTM, transform=TRANSFORM) as target:
            target.write(values, 1)
    on_deck, underpass, outside = Point(500001.5, 6299998.5, 9.9), Point(500001.5, 6299998.5, 6.1),         Point(500000.5, 6299998.5, 10)
    points = gpd.GeoDataFrame(geometry=[on_deck, underpass, outside], crs=CRS_UTM)

    np.testing.assert_array_equal(deck_cuts_m(points, dem), [4, 0, 0])
    cut_path(dem).unlink()
    with pytest.raises(FileNotFoundError, match="_cut.tif"):
        deck_cuts_m(points, dem)
