"""Keep surface elevations inside GeoDanmark buildings and terrain elsewhere."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.plot import plotting_extent
from rasterio.windows import Window

from depression_map.merge_terrain_surface import _iter_merged_tiles, _read_buildings

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def create_building_elevation(
    terrain_path: Path, surface_path: Path, buildings_path: Path, output_path: Path,
) -> None:
    """Stream aligned rasters; select buildings by pixel centre, without a buffer."""
    if output_path.resolve() in {
        terrain_path.resolve(), surface_path.resolve(), buildings_path.resolve(),
    }:
        raise ValueError("Output must not overwrite an input.")
    if output_path.exists():
        raise FileExistsError(output_path)
    with rasterio.open(terrain_path) as terrain, rasterio.open(surface_path) as surface:
        buildings = _read_buildings(terrain, surface, buildings_path)
        profile = terrain.profile.copy()
        profile.update(
            driver="GTiff", dtype="float32", nodata=np.nan, tiled=True,
            blockxsize=512, blockysize=512, compress="deflate", predictor=3,
            BIGTIFF="YES",
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        partial = output_path.with_name(output_path.name + ".part")
        if partial.exists():
            raise FileExistsError(partial)
        building_pixels = 0
        missing_surface_pixels = 0
        try:
            with rasterio.open(partial, "w", **profile) as target:
                target.set_band_description(1, "Terrain with surface elevations inside buildings")
                target.update_tags(
                    terrain_source=str(terrain_path.resolve()),
                    surface_source=str(surface_path.resolve()),
                    buildings_source=str(buildings_path.resolve()),
                    buildings_layer="bygning",
                    building_pixel_rule="pixel centre inside footprint; no buffer",
                    missing_surface_rule="NoData inside buildings; no terrain fallback",
                )
                for window, result, count, missing in _iter_merged_tiles(terrain, surface, buildings):
                    building_pixels += count
                    missing_surface_pixels += missing
                    target.write(result, 1, window=window)
                target.update_tags(
                    building_pixels=building_pixels,
                    missing_surface_building_pixels=missing_surface_pixels,
                )
            partial.replace(output_path)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Created {output_path}; {building_pixels:,} building pixels, "
          f"{missing_surface_pixels:,} with missing surface data.", flush=True)


def plot_elevations(paths: tuple[Path, Path, Path], output_path: Path) -> None:
    """Compare all three at a common colour scale with a full-resolution town detail."""
    titles = ("Terrain", "Surface (buildings and trees)", "Combined (buildings, no trees)")
    overview = []
    detail = []
    with rasterio.open(paths[0]) as source:
        # This is the Stovring rectangle used by the existing depression comparison.
        from rasterio.warp import transform_bounds
        from rasterio.windows import from_bounds

        bounds = transform_bounds("EPSG:4326", source.crs, 9.851881, 56.892981, 9.854063, 56.894049)
        requested = from_bounds(*bounds, transform=source.transform)
        start_col, start_row = int(np.floor(requested.col_off)), int(np.floor(requested.row_off))
        end_col = int(np.ceil(requested.col_off + requested.width))
        end_row = int(np.ceil(requested.row_off + requested.height))
        window = Window(start_col, start_row, end_col - start_col, end_row - start_row)
        window = window.intersection(Window(0, 0, source.width, source.height))
        overview_extent = (source.bounds.left, source.bounds.right, source.bounds.bottom, source.bounds.top)
        detail_extent = plotting_extent(source.read(1, window=window), source.window_transform(window))
        crs = source.crs.to_string()
    for path in paths:
        with rasterio.open(path) as source:
            ratio = min(1.0, 1800 / max(source.shape))
            values = source.read(
                1, out_shape=(max(1, round(source.height * ratio)), max(1, round(source.width * ratio))),
                masked=True, resampling=Resampling.nearest,
            )
            overview.append(values * source.scales[0] + source.offsets[0])
            values = source.read(1, window=window, masked=True)
            detail.append(values * source.scales[0] + source.offsets[0])
    figure, axes = plt.subplots(2, 3, figsize=(18, 11), layout="constrained")
    try:
        for row, (datasets, extent, label) in enumerate((
            (overview, overview_extent, "Full extent (sampled for display)"),
            (detail, detail_extent, "Stovring detail (native 0.4 m grid)"),
        )):
            finite = [data.compressed() for data in datasets]
            finite = [values[np.isfinite(values)] for values in finite]
            if not any(values.size for values in finite):
                raise ValueError(f"No valid elevations for {label}.")
            vmin = min(float(values.min()) for values in finite if values.size)
            vmax = max(float(values.max()) for values in finite if values.size)
            for col, (title, data) in enumerate(zip(titles, datasets)):
                image = axes[row, col].imshow(
                    data, extent=extent, origin="upper", cmap="terrain", vmin=vmin, vmax=vmax,
                    interpolation="nearest",
                )
                axes[row, col].set_title(f"{title}\n{label}")
                axes[row, col].set_xlabel("Easting (m)")
                axes[row, col].set_ylabel("Northing (m)")
                axes[row, col].ticklabel_format(style="plain", useOffset=False)
            figure.colorbar(image, ax=axes[row, :], label="Elevation (m)")
        figure.suptitle(f"Surface only inside GeoDanmark building footprints; terrain everywhere else | {crs}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=180)
    finally:
        plt.close(figure)
    print(f"Created {output_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain", type=Path, default=ROOT / "data" / "elevation" / "terrain.tif")
    parser.add_argument("--surface", type=Path, default=ROOT / "data" / "elevation" / "surface.tif")
    parser.add_argument("--buildings", type=Path, default=ROOT / "data" / "land_surface" / "geodanmark.gpkg")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "elevation" / "terrain_buildings.tif")
    parser.add_argument("--plot", type=Path, default=ROOT / "tmp" / "elevation_comparison.png")
    args = parser.parse_args()
    create_building_elevation(args.terrain, args.surface, args.buildings, args.output)
    plot_elevations((args.terrain, args.surface, args.output), args.plot)


if __name__ == "__main__":
    main()
