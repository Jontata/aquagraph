import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preprocess.culverts import burn_culverts
from preprocess.stream_crossings import barrier_m, check_crossings, upstream_km

UTM = CRS.from_epsg(25832)
TRANSFORM = from_origin(500000, 6300000, 1, 1)
SIZE = 80


def world(col, row, z=None):
    x, y = TRANSFORM * (col, row)
    return (x, y) if z is None else (x, y, z)


def stream_frame(lines, directions=None):
    return gpd.GeoDataFrame(
        {"id_lokalId": [f"s{i}" for i in range(len(lines))], "vandloebstype": "Almindelig",
         "faldretning": directions or ["Samme"] * len(lines)},
        geometry=lines, crs=UTM,
    )


def test_upstream_follows_heights_over_a_wrong_direction_flag():
    tributary = LineString([(0, 0, 5), (10, 0, 4)])
    reversed_digitised = LineString([(10, 0, 4), (10, -10, 4.5)])  # flagged Samme but runs uphill
    main = LineString([(10, 0, 4), (10, 10, 4), (20, 10, 3)])
    lengths = upstream_km(stream_frame([tributary, reversed_digitised, main]))
    np.testing.assert_allclose(lengths * 1000, [10, 10, 40])


def test_barrier_is_the_lowest_pass_above_the_higher_end():
    z = np.array([[1, 6, 2], [1, 3, 2], [1, 6, 2]], dtype=float)
    inside = np.ones_like(z, dtype=bool)
    source, target = np.zeros_like(inside), np.zeros_like(inside)
    source[:, 0], target[:, 2] = True, True
    assert barrier_m(z, inside, source, target) == 1
    inside[1, 1] = False
    assert barrier_m(np.where(inside, z, np.inf), inside, source, target) == 4


@pytest.fixture
def dammed_stream(tmp_path):
    """A stream along row 40 (bed 1.8 to 1.2) dammed by a road embankment 6 m high on columns 37 to 43."""
    elevation = np.full((SIZE, SIZE), 4.0, dtype=np.float32)
    elevation[39:42] = np.linspace(1.8, 1.2, SIZE, dtype=np.float32)
    elevation[:, 37:44] = 6
    dem = tmp_path / "dem.tif"
    with rasterio.open(dem, "w", driver="GTiff", height=SIZE, width=SIZE, count=1, dtype="float32",
                       crs=UTM, transform=TRANSFORM) as target:
        target.write(elevation, 1)
    land = tmp_path / "land.gpkg"
    stream_frame([LineString([world(0.5, 40.5, 1.8), world(79.5, 40.5, 1.2)])]).to_file(
        land, layer="vandloebsmidte", driver="GPKG")
    gpd.GeoDataFrame(geometry=[LineString([world(40, 0), world(40, 80)])], crs=UTM).to_file(
        land, layer="vejmidte", driver="GPKG")
    gpd.GeoDataFrame(geometry=[], crs=UTM).to_file(land, layer="jernbane", driver="GPKG")
    culvert = LineString([world(35, 40.5, 1.6), world(45, 40.5, 1.4)])
    for layer, lines in [("dhmlinje", [culvert]), ("dhmhestesko", [])]:
        gpd.GeoDataFrame({"id_lokalId": [f"{layer}-{i}" for i in range(len(lines))],
                          "brugesHer": ["Generel"] * len(lines)}, geometry=lines, crs=UTM).to_file(
            land, layer=layer, driver="GPKG")
    return dem, land, elevation


def test_check_reports_a_dammed_crossing_and_its_culvert(dammed_stream):
    dem, land, _ = dammed_stream
    table = check_crossings(dem, land)

    assert len(table) == 1
    row = table.iloc[0]
    upstream_end_bed = 1.8 - 0.6 * (40 - 20 - 3) / SIZE  # lowest cell within END_M of the reach's upper end
    assert not row.is_open and row.barrier_m == pytest.approx(6 - upstream_end_bed, abs=0.05)
    assert row.adaptation == "dhmlinje:dhmlinje-0" and row.crosses == "vejmidte"
    assert row.upstream_km == pytest.approx(0.079, abs=0.005)


def test_check_passes_once_the_culvert_is_burned(dammed_stream):
    dem, land, elevation = dammed_stream
    burn_culverts(elevation, land, transform=TRANSFORM, crs=UTM)
    with rasterio.open(dem, "r+") as target:
        target.write(elevation, 1)

    assert check_crossings(dem, land).is_open.all()
