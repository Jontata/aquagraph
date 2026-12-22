import json
import sys
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import box

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS / "fetch")]
import datafordeler_bbr  # noqa: E402
from preprocess.bbr import (  # noqa: E402
    flood_damage_dkk, has_wall, price_footprints, read_priced_buildings, write_priced_buildings,
)

UTM = CRS.from_epsg(25832)
TRANSFORM = from_origin(500000, 6300000, 1, 1)
SIZE = 60
HOUSE = 120
GARAGE = 910


def square(x, y, size=6):
    return box(500000 + x, 6299940 + y, 500000 + x + size, 6299940 + y + size)


def footprints(*rows):
    return gpd.GeoDataFrame({"BBRUUID": [row[0] for row in rows]}, geometry=[row[1] for row in rows], crs=UTM)


def record(bbr_id, x=30, y=30, *, use=HOUSE, area=100, status="6"):
    return {"id_lokalId": bbr_id, "status": status, "byg021BygningensAnvendelse": str(use),
            "byg041BebyggetAreal": area, "byg404Koordinat": f"POINT ({500000 + x} {6299940 + y})"}


def price(records, buildings):
    return price_footprints(pd.DataFrame(records), buildings)


@pytest.mark.parametrize("use, area, expected", [
    (HOUSE, 100, 125700), (510, 10, 12490), (211, 100, 35163), (999, 10, 10000), (12345, 10, 10000),
    (None, 10, 10000), (GARAGE, 40, 30000), (585, None, 30000), (HOUSE, None, np.nan), (HOUSE, 0, np.nan),
])
def test_damage_follows_the_use_and_built_area(use, area, expected):
    result = flood_damage_dkk(pd.Series([use]), pd.Series([area], dtype=float))
    assert result.iloc[0] == pytest.approx(expected, nan_ok=True)


def test_an_id_link_wins_over_the_position():
    result = price([record("a", 41, 41)], footprints(("a", square(5, 5)), (None, square(40, 40))))
    assert result.geometry.tolist() == [square(5, 5)]


@pytest.mark.parametrize("x, matched", [(7, True), (15, True), (17, False)])
def test_records_without_a_link_go_to_a_footprint_within_five_metres(x, matched):
    assert len(price([record("a", x, 7)], footprints((None, square(5, 5))))) == matched


def test_a_record_equally_near_two_footprints_stays_unmatched():
    pair = footprints((None, square(0, 0)), (None, square(10, 0)))
    assert price([record("a", 8, 3)], pair).empty


def test_only_completed_priced_buildings_count():
    records = [record("a", 7, 7, status="11"), record("b", 7, 7, area=None), record("c")]
    assert price(records, footprints((None, square(5, 5)))).empty


def test_buildings_on_one_footprint_add_up_and_split_footprints_count_once():
    buildings = footprints(("a", square(5, 5)), ("split", square(20, 20)), ("split", square(40, 20)))
    result = price([record("a"), record("b", 7, 7, use=GARAGE), record("split")], buildings)
    assert sorted(result.damage_dkk) == [125700, 155700]
    split = result.geometry[result.damage_dkk == 125700].iloc[0]
    assert split.equals(square(20, 20).union(square(40, 20)))


@pytest.fixture
def heights(tmp_path):
    surface = np.zeros((SIZE, SIZE), np.float32)
    surface[40:60, 0:20] = 3  # x 0-20, y 0-20
    paths = tmp_path / "terrain.tif", tmp_path / "surface.tif"
    for path, values in zip(paths, (np.zeros_like(surface), surface)):
        with rasterio.open(path, "w", driver="GTiff", width=SIZE, height=SIZE, count=1, dtype="float32",
                           crs=UTM, transform=TRANSFORM, nodata=-9999) as raster:
            raster.write(values, 1)
    return paths


def test_a_wall_needs_height_on_half_of_the_footprint(heights):
    cases = gpd.GeoSeries([
        square(5, 5), square(40, 40), square(17, 5), square(16, 5), square(18, 5),
    ], crs=UTM)
    assert has_wall(cases, *heights) == [True, False, True, True, False]


def test_written_layer_is_read_back_per_area(tmp_path, heights):
    geodanmark, bbr, output = tmp_path / "geodanmark.gpkg", tmp_path / "bbr.json", tmp_path / "buildings.gpkg"
    footprints(("a", square(5, 5)), ("b", square(40, 40))).to_file(geodanmark, layer="bygning")
    bbr.write_text(json.dumps([record("a"), record("b")]))

    write_priced_buildings(bbr, geodanmark, *heights, output)

    assert read_priced_buildings(output, tuple(square(0, 0, SIZE).bounds), UTM).has_wall.tolist() == [True, False]
    near = read_priced_buildings(output, tuple(square(0, 0, 20).bounds), UTM)
    assert near.geometry.tolist() == [square(5, 5)]


def answer(ids, cursor=None):
    nodes = [{"id_lokalId": i, "byg404Koordinat": {"wkt": "POINT (1 2)"}} for i in ids]
    return {"data": {"BBR_Bygning": {"nodes": nodes, "pageInfo": {"hasNextPage": bool(cursor), "endCursor": cursor}}}}


def test_fetch_follows_pages_and_flattens_the_point(tmp_path):
    with patch.object(datafordeler_bbr, "datafordeler_api_key", return_value="key"), \
            patch.object(datafordeler_bbr, "post_json", side_effect=[answer("ab", "next"), answer("c")]) as post:
        datafordeler_bbr.fetch("bbr", (0, 0, 1, 1), tmp_path)
    records = json.loads((tmp_path / "land_surface/bbr.json").read_text())
    assert [r["id_lokalId"] for r in records] == ["a", "b", "c"]
    assert records[0]["byg404Koordinat"] == "POINT (1 2)"
    assert [call.args[2]["variables"]["after"] for call in post.call_args_list] == [None, "next"]


@pytest.mark.parametrize("bad", [{"errors": ["no"]}, answer("aa")])
def test_fetch_rejects_errors_and_repeated_buildings(bad):
    with patch.object(datafordeler_bbr, "post_json", return_value=bad), pytest.raises(RuntimeError):
        datafordeler_bbr.bbr_buildings((0, 0, 1, 1), "key")
