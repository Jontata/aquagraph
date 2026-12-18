"""scripts/fetch: merging Datafordeler tiles into one raster clipped to the bbox."""

import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "fetch"))

import datafordeler_raster  # noqa: E402
from datafordeler_raster import assert_matches_tiles, merge_tiles  # noqa: E402

TILE_CELLS = 20  # a 40 × 40 mosaic, large enough for the 32× overview
CRS_25832 = CRS.from_epsg(25832)
ORIGIN = (500000.0, 6200000.0)  # bottom-left of the 2 × 2 tile mosaic, 1 m cells
BBOX_ON_GRID = (ORIGIN[0] + 3, ORIGIN[1] + 2, ORIGIN[0] + 37, ORIGIN[1] + 37)  # tile seams at merged row and column 17


def mosaic(dtype, bands):
    """Smooth values (JPEG keeps them within tolerance) for the whole mosaic, north row first."""
    rows, cols = np.mgrid[0:2 * TILE_CELLS, 0:2 * TILE_CELLS]
    return np.stack([(rows * 3 + cols * 2 + band * 10).astype(dtype) for band in range(bands)])


def write_tiles(directory, values):
    paths = []
    for tile_row in range(2):
        for tile_col in range(2):
            left, top = ORIGIN[0] + tile_col * TILE_CELLS, ORIGIN[1] + (2 - tile_row) * TILE_CELLS
            path = directory / f"tile_{tile_row}_{tile_col}.tif"
            with rasterio.open(path, "w", driver="GTiff", width=TILE_CELLS, height=TILE_CELLS, count=values.shape[0],
                               dtype=values.dtype, crs=CRS_25832, transform=from_origin(left, top, 1, 1)) as tile:
                tile.write(values[:, tile_row * TILE_CELLS:(tile_row + 1) * TILE_CELLS,
                                  tile_col * TILE_CELLS:(tile_col + 1) * TILE_CELLS])
            paths.append(path)
    return paths


@pytest.mark.parametrize("dtype, bands", [(np.float32, 1), (np.uint8, 4)])
def test_merged_raster_covers_exactly_the_bbox_and_matches_the_tiles(tmp_path, monkeypatch, dtype, bands):
    monkeypatch.setattr(datafordeler_raster, "BLOCK_SIZE", 16)  # seams fall inside the second row of blocks
    values = mosaic(dtype, bands)
    tiles = write_tiles(tmp_path, values)

    merge_tiles(tiles, tmp_path / "merged.tif", BBOX_ON_GRID)
    assert_matches_tiles(tiles, tmp_path / "merged.tif")

    with rasterio.open(tmp_path / "merged.tif") as merged:
        assert tuple(merged.bounds) == BBOX_ON_GRID
        merged_values = merged.read().astype(np.int16 if dtype == np.uint8 else dtype)
    expected = values[:, 2 * TILE_CELLS - 37:2 * TILE_CELLS - 2, 3:37]  # rows counted from the north edge
    assert np.abs(merged_values - expected).max() <= (10 if dtype == np.uint8 else 0)


def test_a_bbox_beyond_the_tiles_is_clipped_to_them(tmp_path):
    values = mosaic(np.float32, 1)
    tiles = write_tiles(tmp_path, values)

    merge_tiles(tiles, tmp_path / "merged.tif", (ORIGIN[0] - 5, ORIGIN[1] - 5, ORIGIN[0] + 45, ORIGIN[1] + 45))

    with rasterio.open(tmp_path / "merged.tif") as merged:
        assert tuple(merged.bounds) == (ORIGIN[0], ORIGIN[1], ORIGIN[0] + 40, ORIGIN[1] + 40)
        np.testing.assert_array_equal(merged.read(), values)


def test_a_bbox_off_the_cell_grid_is_refused(tmp_path):
    tiles = write_tiles(tmp_path, mosaic(np.float32, 1))

    with pytest.raises(ValueError, match="cell grid"):
        merge_tiles(tiles, tmp_path / "merged.tif", (BBOX_ON_GRID[0] + 0.5, *BBOX_ON_GRID[1:]))
