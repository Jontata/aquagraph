"""Aerial photo and elevation models from Datafordeler, merged from 1 × 1 km tiles into one GeoTIFF per source.

orthophoto: 10 cm aerial photo (GeoDanmark Ortofoto, spring) with red, green, blue and near-infrared bands.
terrain:    0.4 m ground heights in metres, without buildings and vegetation (DHM Terræn).
surface:    0.4 m heights in metres of the top surface, including buildings and vegetation (DHM Overflade).

The merged file covers exactly the bbox, which must lie on the tiles' cell grid. Tiles are deleted once the merged
file matches them where they overlap. Delete the merged file to fetch a source again.
"""

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window, from_bounds

from common import datafordeler_api_key, download_file, get_json

BASE_URL = "https://api.datafordeler.dk/FileDownloads/v1.0"
DATASETS = {
    "orthophoto": ("geodko", "GeoDKO10cm", "imagery"),
    "terrain": ("dhm", "Terraen", "elevation"),
    "surface": ("dhm", "Overflade", "elevation"),
}
WORKERS = 4
EDGE_INSET_M = 1
BLOCK_SIZE = 512
OVERVIEW_FACTORS = [2, 4, 8, 16, 32]
JPEG_TOLERANCE = 10


def list_tiles(api_key: str, register: str, dataset: str, bbox) -> list[dict]:
    min_x, min_y, max_x, max_y = bbox
    tiles, page, total_pages = [], 1, 1
    while page <= total_pages:
        data = get_json(f"{BASE_URL}/GetAvailableRasterFileDownloads", {
            "register": register, "datasetname": dataset, "Pagenumber": page, "apiKey": api_key,
            "MinX": min_x + EDGE_INSET_M, "MinY": min_y + EDGE_INSET_M,
            "MaxX": max_x - EDGE_INSET_M, "MaxY": max_y - EDGE_INSET_M,
        })
        total_pages = data["paginationMetadata"]["totalPages"]
        tiles += data["availableFileDownloads"]
        page += 1
    return tiles


def download_tiles(api_key: str, tiles: list[dict], tile_dir: Path) -> None:
    tile_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    for tile in tiles:
        target = tile_dir / tile["fileName"]
        if not target.exists() or target.stat().st_size != tile["fileSizeInBytes"]:
            pending.append(tile)
    print(f"Reusing {len(tiles) - len(pending)}/{len(tiles)} tiles, downloading {len(pending)}", flush=True)

    def download(tile: dict) -> None:
        target = tile_dir / tile["fileName"]
        download_file(f"{BASE_URL}/GetRasterFile", {"Id": tile["id"], "apiKey": api_key}, target,
                      tile["fileSizeInBytes"])
        print(f"  {target.name}")

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(download, pending))


def intersection(first, second):
    return (max(first[0], second[0]), max(first[1], second[1]), min(first[2], second[2]), min(first[3], second[3]))


def window_of(bounds, transform) -> Window:
    return from_bounds(*bounds, transform).round_offsets().round_lengths()


def clipped_bounds(sources, bbox, cell_size: float):
    """The tiles' union clipped to bbox, checked to lie on the tiles' cell grid."""
    union = (min(source.bounds.left for source in sources), min(source.bounds.bottom for source in sources),
             max(source.bounds.right for source in sources), max(source.bounds.top for source in sources))
    bounds = intersection(union, bbox)
    offsets = (np.array(bounds) - np.tile(union[:2], 2)) / cell_size
    if not np.allclose(offsets, offsets.round()):
        raise ValueError(f"bbox {bbox} is not on the tiles' {cell_size} m cell grid")
    return bounds


def merge_tiles(tile_paths: list[Path], target: Path, bbox) -> None:
    """Writes whole rows of blocks at once, so each JPEG block is compressed once from the tiles' pixels."""
    print(f"Reading metadata for {len(tile_paths)} tiles", flush=True)
    sources = [rasterio.open(path) for path in tile_paths]
    first = sources[0]
    cell_size = first.res[0]
    left, bottom, right, top = clipped_bounds(sources, bbox, cell_size)
    is_float = first.dtypes[0].startswith("float")
    width, height = round((right - left) / cell_size), round((top - bottom) / cell_size)
    profile = {
        "driver": "GTiff", "crs": first.crs, "dtype": first.dtypes[0], "count": first.count, "nodata": first.nodata,
        "width": width, "height": height, "transform": from_origin(left, top, cell_size, cell_size),
        "tiled": True, "blockxsize": BLOCK_SIZE, "blockysize": BLOCK_SIZE, "BIGTIFF": "IF_SAFER",
        **({"compress": "deflate", "predictor": 3} if is_float else {"compress": "jpeg", "jpeg_quality": 90}),
    }
    with rasterio.open(target, "w", **profile) as merged:
        merged.colorinterp = first.colorinterp
        for row in range(0, height, BLOCK_SIZE):
            print(f"Merging rows {row}/{height}", flush=True)
            strip = Window(0, row, width, min(BLOCK_SIZE, height - row))
            strip_bounds = rasterio.windows.bounds(strip, merged.transform)
            values = np.full((first.count, strip.height, width), first.nodata or 0, first.dtypes[0])
            for source in sources:
                overlap = intersection(source.bounds, strip_bounds)
                if overlap[0] >= overlap[2] or overlap[1] >= overlap[3]:
                    continue
                rows, cols = window_of(overlap, merged.window_transform(strip)).toslices()
                values[:, rows, cols] = source.read(window=window_of(overlap, source.transform))
            merged.write(values, window=strip)
        for source in sources:
            source.close()
        print("Building reduced-resolution overviews", flush=True)
        merged.build_overviews(OVERVIEW_FACTORS, Resampling.average)
    print(f"merged {len(tile_paths)} tiles")


def assert_matches_tiles(tile_paths: list[Path], merged_path: Path) -> None:
    with rasterio.open(merged_path) as merged:
        for index, path in enumerate(tile_paths, 1):
            print(f"Verifying {index}/{len(tile_paths)}: {path.name}", flush=True)
            with rasterio.open(path) as tile:
                overlap = intersection(tile.bounds, merged.bounds)
                tile_values = tile.read(window=window_of(overlap, tile.transform))
                merged_values = merged.read(window=window_of(overlap, merged.transform))
            if tile_values.dtype.kind == "f":
                is_match = np.array_equal(tile_values, merged_values)
            else:
                is_match = np.abs(tile_values.astype(np.int16) - merged_values).max() <= JPEG_TOLERANCE
            if not is_match:
                raise RuntimeError(f"merged {path.parent.name} differs from {path.name}; tiles kept")
    print(f"merged file matches all {len(tile_paths)} tiles")


def fetch(source: str, bbox, data_dir: Path) -> None:
    register, dataset, theme = DATASETS[source]
    merged = data_dir / theme / f"{source}.tif"
    if merged.exists():
        print(f"{source}: {merged.name} exists, skipped")
        return
    api_key = datafordeler_api_key()
    tiles = list_tiles(api_key, register, dataset, bbox)
    print(f"{source}: {len(tiles)} tiles, {sum(tile['fileSizeInBytes'] for tile in tiles) / 1e9:.1f} GB")
    tile_dir = data_dir / theme / "tiles" / source
    download_tiles(api_key, tiles, tile_dir)
    tile_paths = [tile_dir / tile["fileName"] for tile in tiles]
    partial = merged.with_name(merged.name + ".part")
    merge_tiles(tile_paths, partial, bbox)
    assert_matches_tiles(tile_paths, partial)
    partial.replace(merged)
    shutil.rmtree(tile_dir)
    if not any(tile_dir.parent.iterdir()):
        tile_dir.parent.rmdir()
