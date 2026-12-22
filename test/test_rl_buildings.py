import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import Point, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rl_environment"))
from environment import FLOODED_DEPTH_M, flooded_mask  # noqa: E402
from landscape import focus_buildings, sample_building_bands  # noqa: E402
from preprocess.dem import cut_path  # noqa: E402

CRS_UTM = CRS.from_epsg(25832)
TRANSFORM = from_origin(500000, 6300000, 1, 1)
SIZE = 20
FOOTPRINT = box(500005, 6299985, 500010, 6299990)
ROOF = box(500010, 6299990, 500015, 6299995)  # overlaps one cell of FOOTPRINT's band, at its corner


def write_dem(path, elevation=None, cut=None, nodata=np.nan):
    flat = np.zeros((SIZE, SIZE), dtype=np.float32)
    for raster, values in ((path, elevation), (cut_path(path), cut)):
        with rasterio.open(raster, "w", driver="GTiff", height=SIZE, width=SIZE, count=1, dtype="float32",
                           crs=CRS_UTM, transform=TRANSFORM, nodata=nodata) as target:
            target.write(flat if values is None else values, 1)


def test_band_samples_are_grid_cell_centres_around_the_footprint(tmp_path):
    dem = tmp_path / "dem.tif"
    write_dem(dem)
    buildings = gpd.GeoDataFrame(geometry=[FOOTPRINT], crs=CRS_UTM)
    roofs = gpd.GeoDataFrame(geometry=[FOOTPRINT], crs=CRS_UTM)

    points, building_index = sample_building_bands(buildings, dem, roofs)

    assert len(points) == 24
    np.testing.assert_array_equal(building_index, np.zeros(24, dtype=np.intp))
    band = FOOTPRINT.buffer(0.8).difference(FOOTPRINT)
    for x, y in zip(points.geometry.x, points.geometry.y):
        assert x % 1 == 0.5 and y % 1 == 0.5  # a pixel centre
        assert band.contains(Point(x, y))


def test_band_samples_exclude_an_intersecting_neighbouring_roof(tmp_path):
    dem = tmp_path / "dem.tif"
    write_dem(dem)
    buildings = gpd.GeoDataFrame(geometry=[FOOTPRINT], crs=CRS_UTM)
    roofs = gpd.GeoDataFrame(geometry=[FOOTPRINT, ROOF], crs=CRS_UTM)

    points, building_index = sample_building_bands(buildings, dem, roofs)

    assert len(points) == 23
    for x, y in zip(points.geometry.x, points.geometry.y):
        assert not ROOF.contains(Point(x, y))


def test_a_building_whose_band_leaves_the_grid_is_dropped(tmp_path):
    dem = tmp_path / "dem.tif"
    write_dem(dem)
    edge_footprint = box(500000.2, 6299980.2, 500001, 6299981)  # 0.8 m band crosses the grid edge
    buildings = gpd.GeoDataFrame(geometry=[FOOTPRINT, edge_footprint], crs=CRS_UTM)
    roofs = gpd.GeoDataFrame(geometry=[FOOTPRINT], crs=CRS_UTM)

    points, building_index = sample_building_bands(buildings, dem, roofs)

    assert len(points) == 24
    np.testing.assert_array_equal(np.unique(building_index), [0])


def test_a_building_with_no_ground_samples_is_dropped(tmp_path):
    dem = tmp_path / "dem.tif"
    write_dem(dem)
    fully_roofed = box(500010.4, 6299990.4, 500011, 6299991)
    covering_roof = fully_roofed.buffer(2.0)  # covers the whole 0.8 m band around it
    buildings = gpd.GeoDataFrame(geometry=[fully_roofed], crs=CRS_UTM)
    roofs = gpd.GeoDataFrame(geometry=[fully_roofed, covering_roof], crs=CRS_UTM)

    points, building_index = sample_building_bands(buildings, dem, roofs)

    assert len(points) == 0
    assert len(building_index) == 0


@pytest.mark.parametrize("nodata", [np.nan, -9999])
def test_band_samples_exclude_nodata_cells(tmp_path, nodata):
    dem = tmp_path / "dem.tif"
    elevation = np.zeros((SIZE, SIZE), dtype=np.float32)
    elevation[:, 4] = nodata  # the band's west side
    write_dem(dem, elevation=elevation, nodata=nodata)
    buildings = gpd.GeoDataFrame(geometry=[FOOTPRINT], crs=CRS_UTM)

    points, building_index = sample_building_bands(buildings, dem, buildings)

    assert len(points) == len(building_index) == 17
    assert (points.geometry.x > FOOTPRINT.bounds[0]).all()


def test_a_building_surrounded_by_nodata_is_dropped(tmp_path):
    dem = tmp_path / "dem.tif"
    write_dem(dem, elevation=np.full((SIZE, SIZE), np.nan, dtype=np.float32))
    buildings = gpd.GeoDataFrame(geometry=[FOOTPRINT], crs=CRS_UTM)

    points, building_index = sample_building_bands(buildings, dem, buildings)

    assert len(points) == len(building_index) == 0


def test_band_samples_exclude_cells_lowered_by_a_culvert_cut(tmp_path):
    dem = tmp_path / "dem.tif"
    cut = np.zeros((SIZE, SIZE), dtype=np.float32)
    cut[12] = 1  # a groove along y = 6299987.5, through the band on both sides of FOOTPRINT
    write_dem(dem, elevation=-cut, cut=cut)
    buildings = gpd.GeoDataFrame(geometry=[FOOTPRINT], crs=CRS_UTM)

    points, _ = sample_building_bands(buildings, dem, buildings)

    assert len(points) == 22
    assert (points.geometry.y != 6299987.5).all()


def test_sampling_without_a_cut_raster_raises(tmp_path):
    dem = tmp_path / "dem.tif"
    write_dem(dem)
    cut_path(dem).unlink()
    buildings = gpd.GeoDataFrame(geometry=[FOOTPRINT], crs=CRS_UTM)

    with pytest.raises(FileNotFoundError, match="dem_cut.tif"):
        sample_building_bands(buildings, dem, buildings)


def test_focus_buildings_keeps_only_those_inside_the_square():
    inside = box(500005, 6299985, 500010, 6299990)
    outside = box(600000, 6399980, 600010, 6399990)
    buildings = gpd.GeoDataFrame(geometry=[inside, outside], crs=CRS_UTM)

    focused = focus_buildings(buildings, side_km=1, centre=(500007.5, 6299987.5))

    assert len(focused) == 1
    assert focused.geometry.iloc[0].equals(inside)


def test_a_building_is_flooded_at_exactly_the_five_percent_and_depth_thresholds():
    building_index = np.zeros(20, dtype=np.intp)
    depths = np.full(20, np.float32(0.1), dtype=np.float32)
    depths[0] = FLOODED_DEPTH_M  # exactly 1 of 20 samples, exactly at the depth threshold

    assert flooded_mask(building_index, depths, np.array([20])).tolist() == [True]


def test_a_building_is_not_flooded_just_under_the_five_percent_threshold():
    building_index = np.zeros(21, dtype=np.intp)
    depths = np.full(21, np.float32(0.1), dtype=np.float32)
    depths[0] = FLOODED_DEPTH_M  # 1 of 21 samples is just under 5 %

    assert flooded_mask(building_index, depths, np.array([21])).tolist() == [False]
