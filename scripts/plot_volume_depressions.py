"""Compare minimum depression capacities of 0.1, 0.5, 1, 5, and 10 cubic metres."""

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pyogrio
import rasterio
from rasterio import Affine
from rasterio.plot import plotting_extent
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from shapely.geometry import box

from aquagraph.terrain.hierarchy import (
    build_depression_hierarchy,
    find_spill_edges,
    map_volume_depressions,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import ScalarFormatter


ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS_M3 = (0.1, 0.5, 1, 5, 10)
TOWN_DETAIL_LAT_LON = (56.894049, 9.851881, 56.892981, 9.854063)


def read_local(path: Path, layer: str, roi: gpd.GeoSeries) -> gpd.GeoDataFrame:
    """Spatially filter in the source CRS, then clip to the common plot extent."""
    info = pyogrio.read_info(path, layer=layer)
    if not info["crs"]:
        raise ValueError(f"{path}, layer {layer}: missing CRS.")
    local_roi = roi.to_crs(info["crs"]).iloc[0]
    frame = gpd.read_file(path, layer=layer, bbox=local_roi.bounds)
    frame = frame.to_crs(roi.crs)
    frame = frame.loc[frame.intersects(roi.iloc[0])].copy()
    frame.geometry = frame.geometry.intersection(roi.iloc[0])
    return frame.loc[~frame.geometry.is_empty].copy()


def read_elevation_crop(
    raster_path: Path, bounds: tuple[float, float, float, float],
) -> dict[str, np.ndarray]:
    """Read an outward pixel-aligned crop given two latitude/longitude corners."""
    lat1, lon1, lat2, lon2 = bounds
    if (
        not np.isfinite(bounds).all()
        or not (-90 <= lat1 <= 90 and -90 <= lat2 <= 90)
        or not (-180 <= lon1 <= 180 and -180 <= lon2 <= 180)
        or lat1 == lat2 or lon1 == lon2
    ):
        raise ValueError("Bounds must be two distinct latitude/longitude corners.")
    with rasterio.open(raster_path) as source:
        if source.crs is None:
            raise ValueError(f"{raster_path} has no coordinate reference system.")
        projected = transform_bounds(
            "EPSG:4326", source.crs,
            min(lon1, lon2), min(lat1, lat2), max(lon1, lon2), max(lat1, lat2),
        )
        requested = from_bounds(*projected, transform=source.transform)
        col_start = int(np.floor(requested.col_off))
        row_start = int(np.floor(requested.row_off))
        col_end = int(np.ceil(requested.col_off + requested.width))
        row_end = int(np.ceil(requested.row_off + requested.height))
        window = Window(
            col_start, row_start, col_end - col_start, row_end - row_start,
        ).intersection(Window(0, 0, source.width, source.height))
        elevation = source.read(1, window=window, masked=True).astype(np.float64)
        elevation = elevation * source.scales[0] + source.offsets[0]
        return {
            "elevation": elevation.filled(np.nan),
            "transform": np.array(tuple(source.window_transform(window))),
            "crs": np.array(source.crs.to_string()),
        }


def plot_volume_comparison(
    surface_path: Path, terrain_path: Path, output_dir: Path, *,
    terrain_buildings_path: Path = ROOT / "data" / "elevation" / "terrain_buildings.tif",
    thresholds: Sequence[float] = THRESHOLDS_M3,
    bounds: tuple[float, float, float, float] = TOWN_DETAIL_LAT_LON,
) -> None:
    if len(thresholds) == 0:
        raise ValueError("At least one threshold is required.")
    if not all(np.isfinite(value) and value > 0 for value in thresholds):
        raise ValueError("Volume thresholds must be finite and positive.")
    names = ("surface", "terrain", "terrain_buildings")
    datasets = [
        read_elevation_crop(path, bounds)
        for path in (surface_path, terrain_path, terrain_buildings_path)
    ]
    surface = datasets[0]
    if any(
        surface["elevation"].shape != data["elevation"].shape
        or not np.array_equal(surface["transform"], data["transform"])
        or surface["crs"].item() != data["crs"].item()
        for data in datasets[1:]
    ):
        raise ValueError("All elevation rasters must use the same grid and CRS.")
    affine = Affine(*surface["transform"][:6])
    extent = plotting_extent(surface["elevation"], affine)
    roi = gpd.GeoSeries(
        [box(extent[0], extent[2], extent[1], extent[3])],
        crs=str(surface["crs"].item()),
    )
    geodanmark_path = ROOT / "data" / "land_surface" / "geodanmark.gpkg"
    buildings = read_local(geodanmark_path, "bygning", roi)
    road_edges = read_local(geodanmark_path, "vejkant", roi)
    road_centrelines = read_local(geodanmark_path, "vejmidte", roi)
    pixel_area = abs(affine.a * affine.e - affine.b * affine.d)
    colors = np.random.default_rng(42).uniform(
        0.15, 0.95, size=(surface["elevation"].size, 3),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        len(thresholds), 2 * len(datasets),
        figsize=(12 * len(datasets), 5.75 * len(thresholds)),
        sharex=True, sharey=True, squeeze=False, layout="constrained",
    )
    rows = []
    try:
        figure.suptitle(
            "Volume-qualified water-holding depressions and contributing catchments\n"
            "Original elevations, no rounding | Outside the rectangle = -infinity (open outlet)",
            fontsize=20,
        )
        for dataset_col, (name, data) in enumerate(zip(names, datasets)):
            hierarchy = build_depression_hierarchy(data["elevation"])
            np.savez_compressed(
                output_dir / f"{name}_hierarchy.npz",
                elevation=hierarchy.elevation,
                basin_labels=hierarchy.basin_labels,
                basin_sinks=hierarchy.basin_sinks,
                basin_sink_m=hierarchy.basin_sink_m,
                edge_basins=hierarchy.edge_basins,
                edge_spill_m=hierarchy.edge_spill_m,
                node_children=hierarchy.node_children,
                node_parent=hierarchy.node_parent,
                node_merge_m=hierarchy.node_merge_m,
                node_spill_m=hierarchy.node_spill_m,
                node_sink_m=hierarchy.node_sink_m,
                transform=data["transform"], crs=data["crs"],
                outside_elevation_m=np.array(-np.inf),
            )
            for row, threshold in enumerate(thresholds):
                result = map_volume_depressions(
                    hierarchy, minimum_volume_m3=threshold, pixel_area_m2=pixel_area,
                )
                suffix = f"volume_{threshold:g}m3".replace(".", "p")
                count = result.sink_cells.size - 1
                spill_edges = find_spill_edges(hierarchy, result)
                depression_area = float((result.depression_labels > 0).sum() * pixel_area)
                catchment_area = float((result.catchment_labels > 0).sum() * pixel_area)
                rows.append((name, threshold, count, depression_area, catchment_area))
                np.savez_compressed(
                    output_dir / f"{name}_{suffix}.npz",
                    elevation=hierarchy.elevation,
                    catchment_labels=result.catchment_labels,
                    depression_labels=result.depression_labels,
                    depth_at_spill_m=result.depth_at_spill_m,
                    spill_level_m=result.spill_level_m,
                    sink_elevation_m=result.sink_elevation_m,
                    sink_cells=result.sink_cells,
                    spill_source_indices=spill_edges[:, 0],
                    spill_target_indices=spill_edges[:, 1],
                    transform=data["transform"], crs=data["crs"],
                    outside_elevation_m=np.array(-np.inf),
                    minimum_volume_m3=np.array(threshold),
                    pixel_area_m2=np.array(pixel_area),
                    depression_capacity_m3=result.depression_capacity_m3,
                )
                palette = colors[result.sink_cells[1:]] if count else np.ones((1, 3))
                cmap = ListedColormap(palette)
                for kind_col, (kind, labels, area) in enumerate((
                    ("Depression footprint", result.depression_labels, depression_area),
                    ("Contributing catchment", result.catchment_labels, catchment_area),
                )):
                    axis = axes[row, dataset_col * 2 + kind_col]
                    axis.set_facecolor("#eeeeee")
                    axis.imshow(
                        np.ma.masked_equal(labels, 0),
                        extent=extent, origin="upper", interpolation="nearest",
                        cmap=cmap, vmin=0.5, vmax=max(1, count) + 0.5,
                    )
                    if not buildings.empty:
                        buildings.boundary.plot(
                            ax=axis, color="#222222", linewidth=0.7, zorder=3,
                        )
                    if not road_edges.empty:
                        road_edges.plot(
                            ax=axis, color="#555555", linewidth=0.55, zorder=3,
                        )
                    if not road_centrelines.empty:
                        road_centrelines.plot(
                            ax=axis, color="#d66b00", linewidth=0.85,
                            linestyle="--", zorder=4,
                        )
                    if count:
                        rr, cc = np.unravel_index(
                            result.sink_cells[1:], labels.shape,
                        )
                        x, y = affine * (cc + 0.5, rr + 0.5)
                        axis.scatter(x, y, s=2, marker=".", color="black")
                        spill_rows, spill_cols = np.unravel_index(
                            spill_edges[1:, 0], labels.shape,
                        )
                        spill_x, spill_y = affine * (spill_cols + 0.5, spill_rows + 0.5)
                        axis.scatter(
                            spill_x, spill_y, s=15, marker="^", color="#e00000",
                            edgecolors="white", linewidths=0.35, zorder=6,
                        )
                    else:
                        axis.text(
                            0.5, 0.5, "No qualifying depressions",
                            transform=axis.transAxes, ha="center",
                        )
                    axis.set(
                        title=f"{name.replace('_', ' ').title()} | minimum {threshold:g} m3 | {count:,} retained depressions\n"
                              f"{kind}: {area:,.1f} m2",
                        xlim=extent[:2], ylim=extent[2:], aspect="equal",
                        xlabel="Easting (m)", ylabel="Northing (m)",
                    )
                    for coordinate_axis in (axis.xaxis, axis.yaxis):
                        formatter = ScalarFormatter(useOffset=False)
                        formatter.set_scientific(False)
                        coordinate_axis.set_major_formatter(formatter)
                    axis.tick_params(labelbottom=True, labelleft=True, labelsize=7)
                    axis.tick_params(axis="x", rotation=25)
                print(
                    f"{name} {threshold:g} m3: {count} retained depressions; "
                    f"depressions {depression_area:.2f} m2; catchments {catchment_area:.2f} m2",
                )
        figure.supxlabel(
            f"{surface['crs'].item()} | Matching colors identify the same retained sink. "
            "Black dots mark retained sinks; dark outlines mark GeoDanmark buildings.\n"
            "Red triangles: first spill points (last pixel inside each catchment; one per retained depression).\n"
            "GeoDanmark roads: solid gray edges and dashed orange centrelines.\n"
            "Gray: dry/non-depression cells in footprint panels; draining outside in catchment panels. "
            "Draining outside is label 0.\n"
            "Footprints are connected filling-to-spill areas within each catchment, "
            "not a simultaneous rainfall simulation.",
            fontsize=12,
        )
        figure.savefig(output_dir / "volume_depression_comparison.png", dpi=180)
    finally:
        plt.close(figure)
    with (output_dir / "volume_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((
            "raster", "minimum_volume_m3", "depression_count",
            "depression_area_m2", "catchment_area_m2",
        ))
        writer.writerows(rows)
    print(f"Saved plot, hierarchy, per-threshold mappings and summary to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--surface", type=Path,
        default=ROOT / "data" / "elevation" / "surface.tif",
    )
    parser.add_argument(
        "--terrain", type=Path,
        default=ROOT / "data" / "elevation" / "terrain.tif",
    )
    parser.add_argument(
        "--terrain-buildings", type=Path,
        default=ROOT / "data" / "elevation" / "terrain_buildings.tif",
    )
    parser.add_argument(
        "--bounds", nargs=4, type=float, default=TOWN_DETAIL_LAT_LON,
        metavar=("LAT1", "LON1", "LAT2", "LON2"),
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "tmp" / "volume_depressions")
    args = parser.parse_args()
    lat1, lon1, lat2, lon2 = args.bounds
    plot_volume_comparison(
        args.surface, args.terrain, args.output_dir,
        terrain_buildings_path=args.terrain_buildings,
        bounds=(lat1, lon1, lat2, lon2),
    )


if __name__ == "__main__":
    main()
