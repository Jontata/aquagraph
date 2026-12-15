# aquagraph

A terrain-based, fill-spill-merge flood engine supplying water-depth maps to MAAT.
The constructor merges terrain and building elevations, builds an in-memory depression map,
and summarizes catchment surface classes.
Independent rainfall events use surface-specific runoff and instantaneous fill/spill/merge.
Intervention handling is not implemented yet.
MAAT's in-memory NumPy-to-Hazard adapter
is implemented.

## Code layout

All library modules live inside the `aquagraph` package:

```text
src/aquagraph/
    __init__.py              Public Aquagraph import
    model.py                 Coordinate preparation and independent events
    config.py                Load and validate YAML settings
    defaults.yaml            Bundled road widths and runoff assumptions
    preparation/
        landscape.py         Prepare terrain, surface areas and grid metadata
        elevation.py         Read and merge terrain/building elevations
        surfaces.py          Classify roofs, roads, soils and sewer service
    terrain/
        catchments.py        Downhill flow and equal-height plateau routing
        hierarchy.py         Depression hierarchy and volume filtering
        depressions.py       Assemble depression maps and watershed records
        capacity.py          Binary pool capacities and storage curves
    runoff.py                Rainfall depth to per-leaf runoff volumes
    routing.py               Volume-only fill/spill/merge state
    rendering.py             Saved water state to a float32 depth raster
```

The lifecycle is **prepare landscape once -> calculate event runoff -> route
water -> optionally render depths**. File I/O and classification belong to
preparation; terrain algorithms operate on arrays. Runoff and routing do not
load source files, and rendering consumes a saved result without changing it.
`preparation.prepare_landscape(...)` returns a `PreparedLandscape` containing
the classified depression map, transform, CRS and original raster shape.
It is a preparation boundary, not a disk cache.

The public `from aquagraph import Aquagraph` import, constructor arguments,
cached engine attributes and `simulate(rainfall_mm)` output are unchanged.
Lower-level imports formerly under `depression_map`, `infiltration` and `utils`
now live under `aquagraph.terrain`, `aquagraph.preparation`,
`aquagraph.runoff`, `aquagraph.config`, `aquagraph.routing` and
`aquagraph.rendering`; the examples below use the new paths.
After updating an existing editable installation, rerun
`python -m pip install -e .` from this project to refresh package discovery.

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
    sewer_catchments="data/drainage/sewer_catchments.geojson",  # optional
    runoff_functions=None,  # optional YAML override; None uses bundled config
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
subsequent storms. Loading, masking and preprocessing live in
`src\aquagraph\preparation\landscape.py`, not in the engine class.
Raster handles are closed after reading. Terrain, surface, merged elevation,
and temporary boundary masks are not retained after depression generation;
the engine keeps only depression results, lightweight grid metadata/settings,
and GeoDanmark/soil/sewer/runoff paths. The grid must use a projected metre CRS.
`mimimum_depression_volume_m3` is optional and defaults to **1 m3**.

Optional `simulation_boundaries` polygons are reprojected, cropped to an
outward-aligned raster window, and masked by pixel centres. Polygon edges and
holes are open outlets; input raster NoData remains a barrier.
Without boundaries, the entire raster is processed with open outer edges.
The cached transform describes the cropped grid; `engine.source_shape` retains
the original raster dimensions. Full 35,000 by 35,000 rasters require substantial
memory and processing time (far more than the merged elevation's 4.9 GB), so
supply a local boundary polygon for practical runs.

Soil polygons and road/building geometries are also classified on the cropped
grid during initialization; only their per-catchment areas are retained.
Runoff parameters are loaded and validated once during initialization.
The optional `runoff_functions` YAML path overrides the bundled
`src\aquagraph\defaults.yaml` runoff section; it does not change road widths.
Missing files, invalid parameters and unsupported methods/units/moisture
conditions raise errors. Interventions are not part of the signature yet.

## Surface classes and catchment areas

Initialization creates a temporary `uint8` surface-class array (`uint16` when
`sewer_catchments` is supplied) in
`src\aquagraph\preparation\surfaces.py`. It uses the depression grid's exact shape,
affine transform, CRS and valid mask: the supplied elevation data therefore
uses 0.4 m cells, without resampling. **No surface TIFF is written.**

Each pixel centre receives exactly one class, with priority:

1. **House**: GeoDanmark `bygning` polygons.
2. **Street**: `vejmidte` centre lines buffered by half their configured full width.
3. **Soil**: the remaining ground, classified by `JB_nr` in the soil polygons.
4. **Unknown**: valid ground without soil coverage.

Widths come from the packaged `src\aquagraph\defaults.yaml` mapping
`road_widths_m`. Fictitious (`Fiktiv`) segments are ignored. Other encountered
categories require a finite positive width; missing/null widths raise errors.
Roads have round buffer end caps. Crossing/duplicate roads and overlapping
buildings are counted only once. Different soil classes overlapping at exposed
pixel centres raise an error instead of silently choosing a feature.
Vectors are reprojected to the grid CRS; road reads include an exterior margin
so buffered lines just outside the crop can still contribute.

```python
watershed = engine.depression_map.watersheds[0]
areas = watershed.surface_areas
print(areas.house_area_m2, areas.street_area_m2)
print(areas.sewered_house_area_m2, areas.nonsewered_house_area_m2)
print(areas.sewered_street_area_m2, areas.nonsewered_street_area_m2)
print(areas.soil_areas_m2)  # {JB_nr: exposed soil area in m2}
print(areas.unknown_area_m2, areas.total_area_m2)
```

These are areas of the **entire contributing catchment**, not only the wet
depression footprint. Every capacity node also has `surface_areas`; a leaf
shares its record with the corresponding watershed, and a merged parent's
areas sum its two children. Do not sum parent and descendant areas together.
Apply rainfall inputs to leaves only to avoid counting the same land twice.

### Sewer-status subdivision

The optional `sewer_catchments` input takes Plandata sewer-catchment polygons.
Existing `type1201a`, **not planned `type1201b`**, controls the subdivision:

| Existing type | Roofs and streets |
| --- | --- |
| 1: combined wastewater/stormwater | Sewered |
| 2: separate wastewater and stormwater | Sewered |
| 4: stormwater-only | Sewered |
| 3: wastewater-only | Nonsewered for stormwater |
| 5: unsewered | Nonsewered |
| 6: other, or outside all supplied polygons | Nonsewered by modeling choice |

The existing/planned distinction is confirmed by the
[municipal Plandata layer legend](https://gis.kolding.dk/agspub/rest/services/gisMiljoe/SpildevandKloakomraader/FeatureServer/12):
`type1201a=1,type1201b=2` is labeled combined, planned separate;
`5,2` is labeled a new area for future separate sewerage. Completion years do
not automatically turn a planned system into an existing one.
[Plandata's guidance](https://www.plandata.dk/vejledning-til-andre-plantyper/sektorplaner/spildevandsplaner-ny-model)
also cautions that these polygons describe the status properties should have
under municipal plans, not a survey of individual connections.

Both roads and roofs are assumed connected inside stormwater-served polygons,
including stormwater-only areas. This is a **polygon-based approximation**, not
proof that a particular inlet or downpipe is connected. Without a sewer input,
no sewer connections are assumed and all house/street areas remain nonsewered.
Missing or invalid existing type codes raise errors. Overlapping polygons with
conflicting sewer-status classifications on house/street pixel centres also
raise errors; duplicate or same-status polygons are harmless.

`house_area_m2` and `street_area_m2` remain **totals** for compatibility.
Their `sewered_*` fields are subsets, and their `nonsewered_*` properties are
the complementary areas. Do not add these subsets to the totals again.
Soil and unknown-ground classes are unchanged. The subdivision is attached to
every watershed and capacity node, with parent counts summed from children.
Runoff uses separate configurable curve numbers for sewered and nonsewered
roofs/streets (see below). Sewer effects are represented only by these effective
curve numbers, not by pipe capacities or a separate water-removal process.

For standalone use, the two steps are available separately:

```python
from aquagraph.preparation.surfaces import create_surface_mapping, add_surface_areas

classes = create_surface_mapping(
    land_cover, soil_properties,
    transform=transform, crs=crs, valid_mask=depressions.valid_mask,
    sewer_catchments=sewer_catchments,  # optional path; omit for the old mapping
)
depressions = add_surface_areas(depressions, classes)
del classes
```

The temporary encoding is 0 = NoData, 1 = unknown, 2 = nonsewered house,
3 = nonsewered street, and `3 + JB_nr` = soil (integer JB codes 1 through 252).
With sewer data, 256 = sewered house and 257 = sewered street; the `uint16`
encoding preserves all existing soil codes without collisions.
`add_surface_areas` returns a new map sharing its existing raster geometry,
without modifying its inputs or retaining the class array. Aquagraph discards
that array automatically after reducing it to areas. The extra class raster
costs one byte per cell temporarily without sewer data, or two with it;
rasterization/counting scratch arrays
are tiled, and only small area records remain afterward. Calling the
NumPy-only `build_depression_map` directly leaves `surface_areas=None` until
this classification step is requested.

These areas feed the event runoff calculation below. Standing-water
infiltration, drainage rates and rainfall time stepping are not implemented.

## Event rainfall simulation

`engine.simulate(rainfall_mm=52)` applies caller-supplied, spatially uniform
total rainfall to an initially dry network and returns one approximate
peak-flood state. **The library does not sample rainfall, select return periods,
or convert an X-year event to rainfall depth.** The caller supplies only the
rainfall amount in mm; there is no duration input or time stepping.
Each call is an independent complete event:
calling it twice does not accumulate water, and zero rainfall returns a dry
map. Rainfall must be finite and nonnegative.

The SCS curve-number method calculates runoff separately for sewered roofs,
nonsewered roofs, sewered streets, nonsewered streets, unknown ground and each
soil class, using the configured initial abstraction:

```text
S = 25400 / CN - 254                  # mm
Ia = initial_abstraction_ratio * S    # default ratio 0.2
Q = 0                                # when P <= Ia
Q = (P - Ia)^2 / (P - Ia + S)         # otherwise, mm
volume = area_m2 * Q / 1000           # m3
```

Unknown ground has CN 100, hence exactly 100% runoff, including zero rainfall.
Curve numbers are not averaged: each class's nonlinear runoff is calculated
before summing its volume. The current soil assumptions and source links are
documented in the bundled YAML. Overrides use the same `runoff:` schema,
millimetre units and antecedent moisture condition `II`. Every encountered
JB class must have configured parameters; missing soil mappings raise errors.

The bundled `runoff.curve_numbers` uses:

| Key | Surface class | CN |
| --- | --- | --- |
| `house` | Nonsewered roofs | 98 |
| `street` | Nonsewered streets | 98 |
| `sewered_house` | Sewered roofs | 85 |
| `sewered_street` | Sewered streets | 85 |

**CN85 is an uncalibrated, provisional effective value**, not a literature
value for sewer-connected asphalt/roofs or measured sewer performance.
It combines surface losses and assumed sewer diversion. At 52 mm rainfall,
CN85 produces about 21.08 mm surface runoff versus 46.26 mm for CN98.
Both values can be adjusted independently for sewered roofs and streets.
Custom runoff YAML files must include `sewered_house` and `sewered_street`;
missing, nonfinite or out-of-range curve numbers raise errors.

Runoff uses the disjoint sewered and nonsewered areas, never both a total and
its subsets. A sewered area must be finite and between zero and its surface
total. Without `sewer_catchments`, all roofs/streets retain the nonsewered
classification. There is **no additional sewer allowance or deduction**.
The reduced runoff is assumed not to enter the modeled surface pools:
local sewer outfalls and sewer backflow are not routed.

Only leaf catchments receive generated runoff; parent surface areas are not
counted again. Runoff from valid label-0 cells already drains outside the
retained network and is not included in its volume accounting. The existing
`WaterSimulation` routes catchment volumes through fill, spill and merge.
The returned `float32` raster matches the cached grid, contains depths in
metres, and preserves NaN at NoData cells. No files are written and no source
rasters, vectors or configuration are reloaded during simulation.

`engine.last_simulation` is initially `None`, then holds the latest successful
event's `WaterAdditionResult`: the capacity graph, per-node stored volumes and
spillovers, retained volume and exterior outflow. Generated **surface**
catchment runoff, after the class-specific effective CN losses, equals retained
volume plus exterior outflow. Sewer diversion is not counted again as
`exterior_outflow_m3`. Invalid calls leave this result
unchanged. Depth arrays and mutable pool states are not retained by the engine.
The inverse-curve approximation means raster-integrated water can differ
slightly from modeled pool storage. Hidden hillside retention is excluded
from the depth raster entirely (see below).

Runoff losses represent an event's initial abstraction and retention, plus
implicit sewer diversion in the effective sewered CNs, not continuing
infiltration from standing water. This is a static peak-flood approximation,
not a computed hydraulic peak or damage estimate. There are no interventions,
travel times, discharge rates, pond/sewer drainage or persistent event state.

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
from aquagraph.preparation.elevation import merge_terrain_surface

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
from aquagraph.terrain import build_depression_map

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
`src\aquagraph\terrain\depressions.py`, with downhill routing in `catchments.py`
and hierarchy/volume filtering in `hierarchy.py`. It does not read or write files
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

Returned label grids use `uint16` for IDs through 65,535 and automatically
fall back to `uint32` above that limit; IDs are never truncated. Stored
`depth_at_spill_m` uses `float32`, preserving NaN at NoData and zero at dry
cells. Elevation processing, volume accumulation, and per-watershed storage
values retain double precision. The three stored grids require 8 bytes per
pixel with `uint16` labels (12 with `uint32`), rather than 24; `valid_mask`
adds one byte per pixel. This reduces retained memory, not preprocessing's
peak memory or the number of cells processed.

The capacity graph additionally retains one `float32` ground-elevation grid
for optional depth rendering, sharing the existing catchment labels. Including
`valid_mask`, retained raster geometry therefore costs 13 bytes per pixel
(17 with `uint32` labels), plus graph records and curve samples. Original
terrain/surface arrays and raster handles are not retained.

Each watershed contains its depression/catchment areas in m2, storage in m3,
floor/spill elevations in metres, bottom pixel, spillover pixel (last inside
its catchment), target pixel (first outside), and `downstream_watershed_id`
(0 for exterior drainage). One deterministic edge represents tied spills.
`hidden_storage_capacity_m3` is its additional unresolved hillside-pond budget.
Spill links can be mutual between neighboring pools: they describe static
fill-to-spill boundaries, not an acyclic flow graph or a time-dependent
flash-flood simulation.

### Volume-based capacity graph

`DepressionMap.capacity_graph` contains the runtime binary merge hierarchy.
Leaves keep their watershed IDs; parent IDs follow their children.
`graph.node(id)` exposes the parent, two children (or `None` for a leaf),
capacity, operating levels and spill connection. Parent capacity includes
child storage: `minimum_volume_m3` is the sum of child capacities, and
`minimum_level_m` is both the merge and future split level. Both children
must fill to this level before the parent becomes active. Equal-height
multiway merges use deterministic binary steps with zero additional storage.

The graph is a forest: exterior-connected pools are not merged into a fake
storage root. Parent ID 0 marks a terminal pool, and spill target leaf ID 0
means permanent exterior loss. Other terminal pools can spill through leaves
of a lower, already exterior-connected pool. `graph.connections` stores the
lowest saddle and pixel pair for each adjacent leaf pair, including exterior
connections; each node selects one outgoing connection and its leaf endpoints.
Connection indices are zero-based; node IDs are one-based.

`graph.storage_curve(id)` provides shared `volume_m3` / `level_m` sample
arrays and `level_for_volume(volume_m3)`. Curves are piecewise-linear inverse
storage functions, compressed to **at most 0.01 m water-level error** against
the exact pixel-derived curve. Bottom, merge and spill endpoints stay exact.
There is no fixed sample limit; complex pools retain more knots.
`curve_error_m` reports the verified maximum error for each node.

```python
from aquagraph.rendering import render_depths
from aquagraph.routing import WaterSimulation

simulation = WaterSimulation(depressions.capacity_graph)
result = simulation.add_water({1: 2.5})  # leaf watershed ID -> added m3
result = simulation.add_water({1: 1.0})  # state persists between calls

for state in result.nodes:
    node = result.capacity_graph.node(state.node_id)
    print(node.capacity_m3, state.stored_volume_m3, state.water_level_m)
    print(state.active, state.spillover_m3)

print(result.retained_volume_m3, result.exterior_outflow_m3)
depth_m = render_depths(result)  # optional float32 raster; NoData is NaN
```

Additions to any leaf automatically address its active merged parent.
Overflow fills the receiving pool and activates parents when both children
are full. Batches process leaf IDs in ascending order, independently of
dictionary insertion order. Invalid IDs and negative/nonfinite volumes are
rejected before modifying state. `snapshot()` retrieves the current state
without adding water; a new `WaterSimulation(graph)` starts dry.
`render_depths(result)` uses the already computed snapshot, even after the
simulation has received more water or has been discarded. The convenience
`simulation.render_depths()` remains available for rendering its current state.
`Aquagraph.simulate` renders its addition result directly, avoiding a second
snapshot. Neither path retains the returned depth array.

Results include the graph, per-node snapshots, batch added volume/exterior
loss, total retained volume and cumulative added/exterior volumes. Only
active nodes have independent water levels. **Sum active nodes only**:
inactive ancestors still report subtree-inclusive stored volume.
`stored_volume_m3` is modeled pool water; each node's separate
`hidden_retained_volume_m3` reports hidden hillside water in its subtree.
Summing both fields over active nodes gives total retained volume.
`spillover_m3` counts this call's transfer across each node's spill; the same
water can traverse several nodes, so these transfers must not be summed as
exterior loss. Mass conservation is checked after each addition.

Within retained catchments, the runtime model intentionally ignores internal
connectivity of absorbed sub-threshold pockets. Its capacities can therefore
differ from the original connected-footprint `Watershed.storage_volume_m3`
and `depth_at_spill_m` summaries, which remain unchanged. Runtime levels and
`render_depths()` consistently use the simplified capacity-graph geometry;
the latter computes `max(level - ground, 0)` within each active pool only
when requested. Curve interpolation can introduce the bounded level error,
so raster-integrated volume need not equal network storage exactly.

### Hidden hillside-pond storage

Small ponds absorbed during volume filtering can sit above the highest water
level reachable by their eventual modeled pool. Their local fill-before-spill
capacity was previously missing. Preparation now records the absorption
levels and calculates an additional `hidden_storage_capacity_m3` per watershed.
Capacity nodes expose the same field; parents sum their children's budgets.
It is **separate from** `capacity_m3`, which still describes modeled pool storage.

Only missing storage is added: each absorbed pond's fill depth is counted
above the highest spill level of the catchment's terminal modeled ancestor.
Storage below that level is already represented by the existing pool geometry
and is excluded, even if it is only reached after several pool merges.
Nested absorbed components use their final fill ceiling instead of summing
overlapping child/parent volumes. Label-0, exterior-draining catchments remain
outside the retained network's accounting. No additional raster is retained.

For each independent event, direct catchment runoff first fills its hidden
budget. Only the surplus enters fill/spill/merge routing and produces depths.
Four omitted 0.5 m3 hillside ponds therefore hold 2 m3 before their
catchment produces modeled pool water. Inter-pool spill does not fill another
catchment's uphill ponds; it enters the receiving pool directly. Hidden water
persists across `WaterSimulation.add_water` calls, but starts at zero in each
new `Aquagraph.simulate` event. It is not shown in the depth raster.

`result.hidden_retained_volume_m3` reports this retained water explicitly;
`result.retained_volume_m3` includes both pool and hidden water:

```text
surface runoff = hidden retention + modeled pool storage + exterior outflow
```

This is a pooled approximation: all local runoff can fill the catchment's
hidden budget, without resolving each pond's contributing area. Existing
curve numbers and initial abstraction are unchanged; their empirical losses
may already include some small-scale detention, so calibration is still
needed. Avoiding geometric double-counting does not remove that uncertainty.

The volume backend models instantaneous addition, fill, spill and merge.
`Aquagraph.simulate` supplies class-specific runoff from independent rainfall
events. Travel times, discharge rates, standing-water infiltration, water
removal and runtime splitting are not implemented.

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
Use `Aquagraph.simulate` for a mass-conserving event after class-specific runoff.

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
- `simulate` returns an event depth array. For finite depth arrays, MAAT constructs a
  `climada.hazard.Hazard` directly in memory, validates it and converts its intensity matrix to CSC.
  Existing road-point centroid assignment and depth sampling therefore remain unchanged.
  Aquagraph preserves NaN at NoData cells, whereas the current MAAT adapter rejects nonfinite
  arrays; domains containing NoData therefore require adapter masking before use with MAAT.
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