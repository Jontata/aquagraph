# aquagraph

Proposed interface for a terrain-based, fill-spill-merge flood engine supplying water-depth maps to MAAT.
The constructor merges terrain and building elevations and builds an in-memory depression map.
Rainfall simulation and intervention handling are not implemented yet; `simulate` raises `NotImplementedError`.
MAAT's in-memory NumPy-to-Hazard adapter
is implemented.

## Python API

For development, install this project into MAAT's Python environment in editable mode:

```bash
python -m pip install -e ../aquagraph
```

The command assumes the working directory is the sibling `maat_rl_rebild` project.
Local source edits then take effect without reinstalling. For deployment, install the Git repository instead:

```bash
python -m pip install "aquagraph @ git+https://github.com/Jontata/aquagraph.git"
```

Git installation requires the repository to be accessible and the package changes to be pushed.
Pin the Git requirement to a tag or commit for reproducible experiments.

The Python interface is:

```python
from aquagraph import Aquagraph

engine = Aquagraph(
    terrain_topography="data/elevation/terrain.tif",
    surface_topography="data/elevation/surface.tif",
    land_cover="data/land_surface/geodanmark.gpkg",
    soil_properties="data/land_surface/soil_jb2019.geojson",
    runoff_functions="data/runoff_functions.yaml",
    mimimum_depression_volume_m3=1.0,  # optional, default 1 m3
)
depth_m = engine.simulate(rainfall_mm=52.0)
```

Topography, land cover and soil are fetched files (see [Data](#data)).
`terrain_topography` is bare terrain; required `surface_topography` supplies roof heights
inside the `land_cover` GeoPackage's `bygning` polygons. Paths are relative to the
process working directory unless absolute. Initialization reads these inputs,
merges them without writing files, and caches `engine.depression_map`,
`engine.transform`, `engine.crs`, and `engine.pixel_area_m2` for reuse by the
future simulation. Loading, masking and preprocessing live in
`src\utils\prepare_depression_map.py`, not in the engine class.
Raster handles are closed after reading. Terrain, surface, merged elevation,
and temporary boundary masks are not retained after depression generation;
the engine keeps only depression results, lightweight grid metadata/settings,
and GeoDanmark/soil/runoff paths. The grid must use a projected metre CRS.
`mimimum_depression_volume_m3` is optional and defaults to **1 m3**.

Optional `simulation_boundaries` polygons are reprojected, cropped to an
outward-aligned raster window, and masked by pixel centres. Polygon edges and
holes are open outlets; input raster NoData remains a barrier.
Without boundaries, the entire raster is processed with open outer edges.
The cached transform describes the cropped grid; `engine.source_shape` retains
the original raster dimensions. Full 35,000 by 35,000 rasters require substantial
memory and processing time (far more than the merged elevation's 4.9 GB), so
supply a local boundary polygon for practical runs.

Soil and optional runoff-function paths are stored for later simulation, not
processed yet; optional paths default to `None`. The example stops at
`simulate`, which still raises `NotImplementedError` rather than returning a
placeholder flood result. Interventions are not part of its signature yet.

## Data

Fetch the Støvring input data (EPSG:25832, not tracked in Git) into `data/`:

```bash
python -m pip install rasterio geopandas
python scripts/fetch all        # or: python scripts/fetch terrain soil
```

Datafordeler sources need `DATAFORDELER_API_KEY` in `.env` (see `.env.example`). Existing files are skipped.

| Source | File |
| --- | --- |
| `terrain` | `data/elevation/terrain.tif` |
| `surface` | `data/elevation/surface.tif` |
| `geodanmark` | `data/land_surface/geodanmark.gpkg` |
| `soil` | `data/land_surface/soil_jb2019.geojson` |
| `sewer` | `data/drainage/sewer_catchments.geojson` |
| `orthophoto` (optional) | `data/imagery/orthophoto.tif` |

See `python scripts/fetch --help` for details.

## Elevation without trees

Use the surface elevation only inside GeoDanmark `bygning` footprints and
terrain everywhere else:

The reusable API accepts the three input paths and returns a 2-D
`numpy.ndarray` with dtype `float32`, on the terrain raster's grid:

```python
from depression_map.merge_terrain_surface import merge_terrain_surface

elevation = merge_terrain_surface(
    "data/elevation/terrain.tif",
    "data/elevation/surface.tif",
    "data/land_surface/geodanmark.gpkg",
)
```

It writes no files and represents NoData as NaN. The full returned array needs
four bytes per cell (about 4.9 GB for the current 35,000 by 35,000 grid).
Install with `python -m pip install -e ".[analysis]"` before using the API.
For memory-efficient GeoTIFF creation and plotting, the script reuses the same
merge logic without allocating the full output array:

```powershell
python -m pip install -e ".[analysis]"
python scripts\create_building_elevation.py
```

This creates `data\elevation\terrain_buildings.tif` without changing the inputs,
and `tmp\elevation_comparison.png` comparing terrain, surface, and the combined
map with common colour scales. The plot includes a sampled full-extent overview
and a native-resolution Stovring detail. The GeoTIFF retains the complete 0.4 m
grid; it is processed in tiles rather than loaded into memory.

Pixels whose centres lie inside building footprints use surface heights, with
no building buffer; footprint holes and all non-building areas use terrain.
Trees outside buildings are therefore excluded, but vegetation overlapping a
building footprint cannot be distinguished from its roof by this rule.
Missing surface data inside buildings remains NoData, not terrain.
Inputs must share the same grid and CRS; building polygons are reprojected.
Existing outputs are rejected rather than overwritten. Paths can be overridden
with `--terrain`, `--surface`, `--buildings`, `--output`, and `--plot`.

Run the focused tests with
`python -m unittest discover -s test -p "test_building_elevation.py"`.

## Volume-qualified depressions and catchments

### In-memory model API

```python
from depression_map import build_depression_map

depressions = build_depression_map(
    elevation,                 # 2-D NumPy/masked array, elevations in metres
    minimum_volume_m3=0.5,
    pixel_area_m2=0.4 * 0.4,   # explicit cell area; do not assume 1 m2 pixels
)

for watershed in depressions.watersheds:
    depression_mask = depressions.depression_labels == watershed.watershed_id
    catchment_mask = depressions.catchment_labels == watershed.watershed_id
    print(watershed.spillover_point, watershed.spillover_target)
    print(watershed.depression_area_m2, watershed.catchment_area_m2)
```

The NumPy-only implementation lives in
`src\depression_map\build_depression_map.py`. It does not read or write files
and does not modify the supplied elevation array. Pixel area is required in
square metres; for an affine raster transform it is `abs(a * e - b * d)`.
Keep CRS/transform metadata with the caller; returned points are zero-based
`(row, column)` pixel coordinates, not world coordinates.

`DepressionMap` returns shared `catchment_labels`, `depression_labels`,
`depth_at_spill_m`, and `valid_mask` grids, plus a tuple of `Watershed` records.
This avoids storing a full-grid mask for every group. Positive labels match
`watershed_id`, and `watersheds[id - 1]` retrieves the matching record.
Label 0 is not a retained watershed; `valid_mask` distinguishes NoData from
valid exterior-draining cells. No qualifying groups returns an empty tuple
and zero label grids.

Each watershed contains its depression/catchment areas in m2, storage in m3,
floor/spill elevations in metres, bottom pixel, spillover pixel (last inside
its catchment), target pixel (first outside), and `downstream_watershed_id`
(0 for exterior drainage). One deterministic edge represents tied spills.
Spill links can be mutual between neighboring pools: they describe static
fill-to-spill boundaries, not an acyclic flow graph or a time-dependent
flash-flood simulation.

### Analysis plots

Depressions qualify only by their minimum **storage volume before overflow**:

```text
storage_volume_m3 = sum(water_depth_at_spill_m * pixel_area_m2)
```

Only the depression's flooded footprint contributes, not its entire uphill
catchment. Pixel area comes from the raster affine determinant: the current
0.4 m grid has 0.16 m2 cells. Heights remain unrounded, and everything beyond
the rectangle is an open outlet at minus infinity.

Install the plotting dependencies with `python -m pip install -e ".[analysis]"`.
From the project directory:

```powershell
$env:PYTHONPATH = "src"; python scripts\plot_volume_depressions.py
```

The script reads `data\elevation\surface.tif`, `data\elevation\terrain.tif`,
and `data\elevation\terrain_buildings.tif` directly, cropping to the pixel-aligned rectangle between
`56.894049, 9.851881` and `56.892981, 9.854063`. No old mapping caches or
precision experiments are required. Generate the terrain-with-buildings raster
using the command in [Elevation without trees](#elevation-without-trees) first.
Use `--surface`, `--terrain`, `--terrain-buildings`, `--bounds
LAT1 LON1 LAT2 LON2`, and `--output-dir` to override these defaults.

This compares **0.1, 0.5, 1, 5, and 10 m3** and saves
`tmp\volume_depressions\volume_depression_comparison.png`, `volume_summary.csv`,
the spill hierarchies, and one mapping NPZ per raster/threshold.
Each group must meet the chosen volume threshold individually; this is not a
minimum-depth or elevation-rounding criterion.

Flooding tracks submerged pixel counts and elevations as the water rises.
A small-capacity basin merges into a qualifying neighbor; if both are too small,
their combined basin retains the deepest bottom and can qualify at a later
spill. A previously qualifying basin keeps its bottom even if a deeper, tiny
pocket joins across a saddle above its own spill. This prevents a disconnected
small pocket from replacing the qualified storage area.

Child pools meeting exactly at the final spill level contribute their stored
water, with zero-depth saddle cells connecting the fill. These zero-depth cells
are traversed but not marked as wet in `depression_labels`. Pools behind a
higher saddle are not counted. The threshold is inclusive and applies to each
group, not the sum of separate groups. The maps describe
independent filling-to-spill states, not one rainfall simulation.

The analysis uses eight-neighbor connectivity with no buffer or external inflow.

1. Build downhill catchments, including a separate outside-draining group.
2. Record the lowest saddle between each pair of catchments.
3. Flood through these saddles in ascending order with union-find, preserving
   the depression merge/spill hierarchy.
4. Merge basins that cannot hold the chosen volume through their spills.
   Two qualifying basins remain separate; a combined basin can qualify later.
5. Propagate from each retained bottom up to its final spill elevation to
   identify its connected depression footprint within its contributing catchment.

Matching colors denote the same retained bottom. The comparison plot shows
five threshold rows and six columns: depression footprints and contributing
catchments for surface, terrain, and terrain-with-buildings, with
GeoDanmark building outlines (`bygning`), solid gray
road edges (`vejkant`), and dashed orange road centrelines (`vejmidte`) on every
panel. The layers in `data\land_surface\geodanmark.gpkg` are reprojected and
clipped to the raster extent. These overlays are visual context only; they do
not change depression or catchment calculations.

Red triangles mark the first spill edge's last pixel inside each retained
catchment, on both footprint and catchment panels. The search starts at the
retained bottom and includes connected cells at or below the spill level,
including dry saddle cells; disconnected low pockets cannot supply a marker.
For tied exits, the lowest flattened source index, then target index, selects
one representative. Each mapping NPZ also exports `spill_source_indices` and
`spill_target_indices`, indexed by group ID, with unused index 0 set to -1.
These are C-order flattened raster indices; the target lies in a different
catchment or the exterior-draining group 0. They need not be positive-depth
pixels: the marker identifies the overflow boundary, not the deepest point.

The `surface_hierarchy.npz` and `terrain_hierarchy.npz` files contain the original
`elevation`, `basin_labels`, `basin_sinks`, `basin_floor_m`, saddle graph
`edge_basins`/`edge_spill_m`, and binary merge tree `node_children`, `node_parent`,
`node_merge_m`, `node_spill_m`, `node_floor_m`. Basin/leaf 0 is the outside
outlet, whose floor is minus infinity. Internal nodes follow the basin leaves;
`node_children` is -1 for leaves, `node_parent` is -1 at the root, and the final
outside-containing root has NaN spill elevation. Equal-height binary merges
represent the same flood level, not additional retained groups.

Each per-threshold NPZ contains:

- `catchment_labels`: contributing area for each retained depression.
- `depression_labels`: the connected area submerged just before that group's spill.
- `depth_at_spill_m`: potential depth there; 0 elsewhere and NaN at NoData.
- `spill_elevation_m`, `floor_elevation_m`, and `sink_indices`: vectors indexed
  by group ID, with unused index 0. Sink indices use crop-local C ordering.
- `storage_volume_m3`: volume at spill per group; unused index 0 is NaN.
- Original `elevation`, `minimum_volume_m3`, `pixel_area_m2`, nine-entry affine
  `transform`, `crs`, and `outside_elevation_m = -inf`.

Positive labels match between the depression and catchment maps. Label 0 is
outlet drainage/no retained group in the catchment map and dry/non-depression
in the depression map; consult finite elevation to distinguish NoData.
Footprints/depths are **independent filling-to-spill states**, not one
mass-conserving rainfall event. A shallow pocket attached to a catchment through
a saddle above its retained spill is not incorrectly inundated. NoData is a
barrier; a valid component disconnected from all outer edges is rejected.
`Aquagraph.simulate` remains unimplemented.

Run the focused tests from the project directory:

```powershell
$env:PYTHONPATH = "src"; python -m unittest discover -s test -p "test_build_depression_map.py"
```

## Configuration

### Runoff functions

From wikipedia

## Inputs

### Initialization

- **Topography:** a single-band, floating-point **GeoTIFF** containing ground/surface elevation in metres,
  not water depth. Use a consistent vertical datum and explicit NoData. Represent buildings and relevant barriers
  before constructing the graph, while preserving real depressions.
- **Simulation boundaries (optional):** a Polygon/MultiPolygon **GeoPackage** with declared CRS, defining the
  area of interest and output mask. Without it, the domain is the full topography extent with all edges open;
  a catchment polygon is preferred later, since water from outside the domain is not added. GeoJSON is an alternative, reprojected from longitude/latitude before use.
  Specify open outlets versus closed boundaries explicitly; no external inflow is added in this initial scope.
  The domain must cover the MAAT assets being assessed.
- **Land cover:** polygons in a **GeoPackage**, one layer per object type (GeoDanmark), distinguishing buildings,
  paving, vegetation, water and other relevant surfaces. Layer names must map to the configured runoff groups.
- **Soil properties:** polygons in a **GeoJSON** or **GeoPackage** with a soil-class attribute (JB number)
  mapping to the runoff-function parameters. For this event-total model, those curves represent soil losses;
  a separate time-dependent infiltration model is not assumed.

Use **EPSG:25832** for the current MAAT setup. The engine rasterizes land cover and soil onto the topography grid,
so they need no alignment. Resolution is configurable, not necessarily the 0.4 m of the terrain model.
Every valid simulation cell needs known elevation, cover and soil/function values.

Precompute flow directions, depression labels, storage geometry and the spill/merge graph. The initial baseline
uses independent events with a dry surface; antecedent wetness is represented by the chosen runoff parameters.

### During runtime

- **Rainfall event:** a non-negative total `P` in **mm**, initially uniform across the domain.
  For example, 52 mm means 52 litres per square metre. This is not mm/hour: duration, rainfall timing and flow
  velocities are not resolved by the event-total model.
- **Interventions (later):** geometry on the simulation CRS, intervention type and magnitude, such as retained
  volume in m3 or changed runoff parameters, including previously installed interventions. Retention cannot
  exceed available water. Terrain/barrier changes may require rebuilding the graph.

## Output

### GeoTIFF

Export one **single-band, float32 GeoTIFF per event**, containing **standing water depth above the local surface
in metres** after redistribution. This is neither terrain elevation nor rainfall total, and is not necessarily
the maximum depth during a real storm.

- Valid cells contain finite, non-negative depths; **0 means dry**.
- Outside-domain or unavailable cells use a declared NoData value, for example `-9999.0`, not a dry-cell label.
- Store the CRS (**EPSG:25832**), affine transform, dimensions and NoData metadata in the file.
- Keep the output grid fixed across RL steps. Any resolution change requires consistent remapping of MAAT assets.

### In-memory return

A GeoTIFF is a file format; its pixel values can instead be returned as a NumPy array.
The runtime return is **`depth_m`**, a `numpy.ndarray` with dtype **`float32`** and shape
**`(height, width)`**, in metres, on exactly the full input topography grid: the same shape, CRS, affine
transform and row/column ordering, without cropping or resampling between events.
The initial MAAT adapter requires finite, non-negative depths in every cell. Masked arrays, NaN, infinity
and negative NoData sentinels are rejected rather than silently converted to dry cells. Masked-domain
output needs a separate explicit contract before it can be supported.

MAAT reads the topography's grid metadata once, after the first successful simulation, and caches its
pixel-centre centroids across samples and episode resets. No flood TIFF is written or read during conversion.
Optional GeoTIFF export can later use a Rasterio
profile containing `driver`, `dtype`, `count`, `height`, `width`, `crs`, `transform` and `nodata`.

With Rasterio, `read(1)` gives `(height, width)`, whereas `read()` gives `(1, height, width)` for a single-band file.
A batch may use `(n_events, height, width)`, but the existing MAAT road-depth update needs **one event at a time**.
An array alone does not carry georeferencing.

### What MAAT actually consumes

The new MAAT fork's [rainfall loader](../maat_rl_rebild/maat/events.py) reads the TIFF into a **`climada.hazard.Hazard`** and
converts `hazard.intensity` to a **SciPy CSC sparse matrix**. An in-memory connection therefore needs an adapter;
MAAT does not currently accept a bare NumPy depth array as its event object.

- Selecting `event_params["rainfall_backend"] = "aquagraph"` creates one real `Aquagraph` instance from
  `aquagraph_params` and reuses it across samples and episode resets. Its `simulate(rainfall_mm=...)` method is
  called instead of loading flood maps. Map preloading and shared map caches are bypassed.
  The default remains `"maps"` and does not import Aquagraph.
  See the [MAAT configuration example](../maat_rl_rebild/README.md#aquagraph-backend-scaffold).
- `simulate` still raises `NotImplementedError`. Once it returns a valid depth array, MAAT constructs a
  `climada.hazard.Hazard` directly in memory, validates it and converts its intensity matrix to CSC.
  Existing road-point centroid assignment and depth sampling therefore remain unchanged.
- Use hazard type **`RainEvent`**, depth units **`m`**, valid event metadata and spatial centroids.
- For one event, `hazard.intensity` has shape **`(1, n_centroids)`**: one row for the event, one column per
  centroid, containing depths in metres. The adapter flattens the raster in C (row-major) order and builds
  centroids in the same order. Event frequency is set to `1/year`, matching the existing TIFF loader's
  single-event convention, not estimating a return period from the rainfall total.
- Preserve the grid and centroid ordering across events: MAAT assigns road sample points to centroids during
  initialization, then [samples and aggregates their depths](../maat_rl_rebild/maat/world.py) using the maximum
  per road edge. Unknown/outside-domain values must not silently become dry roads.
- Disk exports must follow MAAT's configured event paths/names. For interventions modelled by aquagraph, do not
  also apply an equivalent MAAT depth modifier, which would double-count the effect.