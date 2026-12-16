from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import LineString, MultiLineString, Point, box

from aquagraph import Aquagraph
from aquagraph.preparation.culverts import burn_culverts
from aquagraph.preparation.landscape import prepare_landscape

CRS_UTM = CRS.from_epsg(25832)
TRANSFORM = from_origin(500000, 6300000, 1, 1)


def grid_line(*vertices):
    return LineString([(*(TRANSFORM * (col, row)), z) for col, row, z in vertices])


def write_culverts(path, lines, *, layer_crs=CRS_UTM, reproject_to=None):
    frame = gpd.GeoDataFrame(geometry=lines, crs=layer_crs)
    if reproject_to is not None:
        frame = frame.to_crs(reproject_to)
    frame.to_file(path, layer="dhmlinje", driver="GPKG")


def burn(elevation, path):
    return burn_culverts(elevation, path, transform=TRANSFORM, crs=CRS_UTM)


def test_burn_interpolates_across_embankment(tmp_path):
    elevation = np.full((6, 7), 20, dtype=np.float32)
    elevation[:, 3] = [1, 2, 15, 15, 5, 6]
    expected = elevation.copy()
    expected[:, 3] = [1, 1.5, 2.5, 3.5, 4.5, 5.5]
    path = tmp_path / "land.gpkg"
    write_culverts(path, [grid_line((3.5, 0.5, 1), (3.5, 5.5, 6))])

    assert burn(elevation, path) == 1
    np.testing.assert_array_equal(elevation, expected)


def test_burn_diagonal_reaches_cells_clipped_near_corners(tmp_path):
    elevation = np.full((6, 6), 10, dtype=np.float32)
    path = tmp_path / "land.gpkg"
    write_culverts(path, [grid_line((0.5, 0.52, 2), (5.5, 5.52, 2))])

    assert burn(elevation, path) == 1
    expected = np.eye(6, dtype=bool) | np.eye(6, k=-1, dtype=bool)
    np.testing.assert_array_equal(elevation == 2, expected)


def test_burn_keeps_lower_terrain(tmp_path):
    elevation = np.full((3, 5), 2, dtype=np.float32)
    path = tmp_path / "land.gpkg"
    write_culverts(path, [grid_line((0.5, 1.5, 4), (4.5, 1.5, 6))])

    assert burn(elevation, path) == 1
    np.testing.assert_array_equal(elevation, 2)


def test_burn_skips_outside_samples_and_preserves_nodata(tmp_path):
    elevation = np.full((3, 5), 9, dtype=np.float32)
    elevation[1, 2] = np.nan
    path = tmp_path / "land.gpkg"
    crossing = grid_line((-2, 1.5, 3), (3.5, 1.5, 3))
    outside = grid_line((5.5, 1.5, 0), (6.5, 1.5, 0))
    write_culverts(path, [crossing, outside])

    assert burn(elevation, path) == 1
    np.testing.assert_array_equal(elevation[1], [3, 3, np.nan, 3, 9])
    np.testing.assert_array_equal(elevation[[0, 2]], 9)


def test_burn_reprojects_multipart_lines_and_uses_each_vertex(tmp_path):
    elevation = np.full((5, 6), 9, dtype=np.float32)
    path = tmp_path / "land.gpkg"
    first = grid_line((0.5, 0.5, 1), (2.5, 0.5, 5), (4.5, 0.5, 7))
    second = grid_line((1.5, 0.5, 2), (1.5, 4.5, 2))
    write_culverts(path, [MultiLineString([first, second])], reproject_to=4326)

    assert burn(elevation, path) == 1
    np.testing.assert_allclose(elevation[0], [1, 2, 4, 5.5, 6.5, 9], atol=1e-6)
    np.testing.assert_array_equal(elevation[:, 1], 2)


def test_burn_accepts_an_empty_layer(tmp_path):
    path = tmp_path / "land.gpkg"
    write_culverts(path, [])
    elevation = np.full((3, 5), 9, dtype=np.float32)

    assert burn(elevation, path) == 0
    np.testing.assert_array_equal(elevation, 9)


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


@pytest.fixture
def basin_inputs(tmp_path):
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
        geometry=[box(500000, 6299999, 500001, 6300000)], crs=CRS_UTM,
    ).to_file(land_cover, layer="bygning", driver="GPKG")
    gpd.GeoDataFrame(
        {"vejkategori": ["Lille vej"]},
        geometry=[grid_line((100, 100, 0), (101, 100, 0))], crs=CRS_UTM,
    ).to_file(land_cover, layer="vejmidte", driver="GPKG")
    soil = tmp_path / "soil.geojson"
    gpd.GeoDataFrame(
        {"JB_nr": [6]}, geometry=[box(500000, 6299991, 500009, 6300000)], crs=CRS_UTM,
    ).to_file(soil, driver="GeoJSON")
    return {
        "terrain_topography": tmp_path / "terrain.tif",
        "surface_topography": tmp_path / "surface.tif",
        "land_cover": land_cover,
        "soil_properties": soil,
    }


def test_missing_culvert_layer_requires_opt_out(basin_inputs):
    with pytest.raises(ValueError, match="dhmlinje.*burn_culverts=False"):
        prepare_landscape(**basin_inputs)
    with patch("aquagraph.preparation.culverts.read_info", side_effect=AssertionError):
        landscape = prepare_landscape(**basin_inputs, burn_culverts=False)
    assert landscape.depression_map.watersheds


def test_culvert_drains_upstream_pond_into_downstream_basin(basin_inputs):
    write_culverts(basin_inputs["land_cover"], [grid_line((4.5, 4.5, 2), (4.5, 6.5, 0))])
    disabled = Aquagraph(**basin_inputs, burn_culverts=False)
    enabled = Aquagraph(**basin_inputs)

    before = disabled.simulate(160)
    after = enabled.simulate(160)
    assert before[3, 4] > 0
    assert after[3, 4] == 0
    assert after[6, 4] > before[6, 4]
