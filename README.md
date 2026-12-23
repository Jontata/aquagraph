# Aquagraph

Aquagraph is a standalone, terrain-based rainfall flood model. It prepares a
depression graph once, then estimates peak surface-water depths for independent
rainfall events. It needs geospatial inputs and Python libraries, not another
application.

## Core design

### Terrain becomes a graph

The model takes one finished DEM. Preprocessing (`scripts/preprocess/dem.py`)
builds it from bare-ground terrain, with surface elevations inside building
footprints as roof obstacles, then burns GeoDanmark's hydrological adaptation
objects into it. A `dhmlinje` line cuts a two-cell groove at its interpolated
vertex elevations; a `dhmhestesko` horseshoe carries the terrain profile under its
crossbar through a bridge or underpass. Stream stretches the terrain still dams
near a road, railway or adaptation object get a groove at the stream's height.
All open paths through embankments with unlimited culvert capacity; the depth cut
per cell is written next to the DEM so road depths can be read from the deck.
Eight-neighbour downhill routing assigns each cell to the basin of the sink it drains to.
Equal-height plateaus are routed together without changing their elevations.

Depressions form a fill/spill/merge hierarchy with level-volume curves.
Water fills a depression, spills across its saddle, and joins a merged pond
when neighbouring depressions fill. Small depressions below the configured
volume threshold are simplified out of the hierarchy. The curve-number runoff
model accounts for their capacity through initial abstraction.

### Runoff belongs to the contributing catchment

Preprocessing classifies roofs, streets, other paved ground and soil, keeping surface areas for each
catchment. Curve-number runoff converts rainfall in millimetres into local
volumes, with separate assumptions for sewered roofs, streets and paved ground. Sewer status
changes runoff generation; it is not a hydraulic sewer-network simulation.

Each event starts dry. Runoff is routed through the depression graph, passing
any capture elements on its way. Water leaving open domain boundaries is
recorded as outflow.

### Observe assets without retaining a full-area raster

Optional observations are registered during initialization as individual `Point`
geometries. Each point observes its raster cell and retains only its catchment ID
and ground elevation, plus a precomputed mapping of points that can flood.
Points draining outside, or at or above their catchment's maximum reachable pond
level after all ancestor merges, are permanently dry under this model.
Their depth calculations are skipped; the compiled evaluator iterates only over
potentially wet points and resolves pond levels only for their catchments.
The retained graph still routes water, including runoff from unobserved contributing areas.
At runtime, depths follow input row order, retain zeros for excluded points, and use the pond
levels, including merged ponds. Duplicate points retain separate output entries.
Polygon and `MultiPoint` observations are rejected: sampling regions, filtering
roofs and aggregating point depths belong to the caller. Aquagraph does not attach
damage functions or asset-specific meaning to queries.

With observations and `retain_raster=False`, the engine releases full-area
grids after preprocessing. Storms then use only the graph, level-volume curves and
sparse observation/intervention mappings. Preprocessing still needs raster-sized
memory, but it runs once: a graph-only engine can be saved and loaded (below).

Without observations, the default output remains a depth raster. Keeping raster
data is optional, not a requirement for repeated simulations.

### Interventions capture water where it crosses them

Optional capture sites are polygons registered during initialization, such as
road surfaces. A site's cells are the non-roof cells of retained catchments
under it; where sites overlap, the first one owns the cell. A site has one
capture element per catchment it covers, holding a share of the site's
capacities in proportion to its mapped area (or to a larger nominal
`surface_area`, leaving the rest unused). A storm takes two capacities per site
in cubic metres:

- **Flow-through** (planters, soakaways, tanks along a road): an element keeps
  the water crossing its cells up to its capacity: rain on them, runoff from
  cells upstream, spill from upstream ponds entering its catchment, and the
  runoff passed on by elements upstream. The rest flows on to the next element or to
  the catchment's pond.
- **Footprint** (permeable pavement): a capacity depth over the site's own cells
  (capacity over mapped area) keeps runoff generated there before it flows on.

Paths follow the eight-neighbour flow directions and continue through the
small depressions that preparation absorbed, over their spill saddles,
so an element sees its whole upstream area. Elements are lumped: an element's
passed-on runoff leaves at its cell with the largest upstream area. An element keeps
capturing when a pond rises over it. Capture elements start empty for every
event and does not release water during it. The caller supplies current
capacities; action choices, costs and ageing belong outside the flood engine.

### Hidden pond storage and volume-limited transfers

Two additional registrations connect interventions directly to the lowest
retained catchment reached by their coordinates, not to an asset buffer:

- `storage_sites`: individual `Point` geometries. `storage_m3` gives each site's
  hidden storage volume. Incoming water fills this budget before raising the
  surface-water level. Stored water stays out of surface routing for the event;
  colocated storage entries add.
- `transfer_sites`: two-vertex `LineString` geometries, source first and destination
  second. `transfer_m3` gives each connection its independent event-volume budget,
  in cubic metres, not a discharge rate. Transfers run before hidden storage and
  ordinary pond filling. Connections sharing a source divide water proportionally
  to their available budgets; configuration order does not confer priority.
  Once budgets are exhausted, normal height-based fill/spill/merge continues.

Storage points and transfer sources without a retained depression raise
`InterventionConfigError`, including when the supplied runtime capacity is zero.
Destinations may map to another retained catchment or to valid outlet-draining
ground (catchment 0, recorded as outflow). Outside-domain and NoData points are
errors, not implicit outlets. Intervention coordinates are mapped without the
permanently dry observation-point pruning.

Budgets start empty for every `simulate`/`evaluate` event; omitted capacities
mean zero. Transfers can feed other interventions. Connections are assumed
cycle-free, including natural return paths; no cycle detection is performed.
Existing upstream road-capture routing is unchanged.

Event accounting follows:

```text
generated runoff = captured water + hidden stored water + ponded water + outflow
```

Ponded water is surface water in ponds. Internal transfers are not losses.

## Python API

Install from this repository with `python -m pip install .`. Preparation runs Numba-compiled kernels; the first
use in a fresh environment compiles them (tens of seconds), later runs load them from the on-disk cache.

```python
from aquagraph import Aquagraph, LandscapeInputs

inputs = LandscapeInputs(
    terrain="dem.tif",      # finished DEM: roofs merged, culverts burned
    buildings=buildings,    # polygons
    roads=roads,            # centrelines with width_m
    soil=soil,              # optional polygons with a soil_class label
    sewered=sewered,        # optional polygons served by a stormwater sewer
    paved=paved,            # optional polygons of sealed ground outside roofs and roads
)
engine = Aquagraph(inputs)  # optional: simulation_boundaries="boundary.gpkg"
depths_m = engine.simulate(rainfall_mm=52.0)
```

`scripts/preprocess/inputs.py::build_inputs` builds these from the fetched Danish data for one study area's
bounds. `LandscapeInputs` validates the layers once: the DEM is a tiled single-band
GeoTIFF with explicit nodata in a projected metre CRS, and every layer shares
that CRS with valid geometries. Roads are buffered by half their `width_m`.
Each soil label needs a curve number in the runoff config (`curve_numbers.soil_by_class`; the defaults use
hydrologic soil groups A-D). Ground without soil coverage is `unknown`. Paved polygons (driveways, parking,
yards, paths) rank below roofs and streets and above soil, with their own `paved` curve number (street's by
default). Sewered roofs, streets and paved ground use the sewered curve numbers. The model never sees a data
source's field names or codes; the adapters in `scripts/preprocess/` produce these layers from
GeoDanmark, FVM soil and Plandata sewer data, and paved ground from GeoDanmark's colour-infrared orthophoto.
Bundled runoff assumptions provide defaults; `runoff_functions` accepts a runoff YAML override, which may
set `initial_abstraction_ratio_by_class` for per-class initial abstraction. The
existing public parameter
`minimum_depression_volume_m3` controls depression simplification.

`simulation_boundaries` accepts a polygon file or a GeoDataFrame with a CRS.
It selects the retained graph **after analyzing the whole supplied DEM**, not a
terrain-loading window or an artificial open outlet. Selection keeps whole
catchments touching the polygons, their complete merge trees, and all upstream
trees that can spill into them, recursively. Unrelated catchments and downstream
trees that cannot affect the selection are omitted. Holes do not cut hydraulic
connections. Explicit observations, capture sites and pond-intervention endpoints
also seed selection, so requested assets outside the polygons are not silently
made dry. Interventions' registration order and capacity vectors are unchanged.

The original DEM transform and raster extent are preserved; cells outside the
retained area render as NaN. Event water-balance totals cover only retained
catchments. This reduces repeated-event work and saved graph size, but does not
avoid full-DEM terrain analysis or its peak memory. With no boundaries, the full
graph is retained. The source DEM still limits which upstream contributors can
be discovered; no water is invented beyond its edges.

For graph-only operation, also pass `observations` as a georeferenced
GeoDataFrame of `Point` geometries and `retain_raster=False`. The result is a one-dimensional depth
vector in observation row order. For capture, pass `capture_sites` with
polygon geometry and an optional positive nominal `surface_area` in square
metres, then supply `flow_through_m3` and/or `footprint_m3` (one per site) to
`simulate`.

For many layouts on one engine, such as reinforcement-learning steps,
`engine.evaluate(rainfall_mm, flow_through_m3=..., footprint_m3=...)` runs the
same event on a compiled replay of the graph. It returns water depth at each
observation point and the generated, captured, hidden-storage, ponded and outflow volumes, without
rasters or per-node snapshots, and caches runoff per rainfall depth.

Register pond interventions once, then vary their capacities without rebuilding:

```python
import geopandas as gpd
from shapely.geometry import LineString, Point

storage_sites = gpd.GeoDataFrame(
    geometry=[Point(550938.426, 6305805.852)], crs=25832,
)
transfer_sites = gpd.GeoDataFrame(
    geometry=[LineString([(551335.600, 6305755.400), (551472.310, 6305999.540)])],
    crs=25832,
)
engine = Aquagraph(
    inputs, observations=points, retain_raster=False,
    storage_sites=storage_sites, transfer_sites=transfer_sites,
)
event = engine.evaluate(52, storage_m3=[343], transfer_m3=[1440])
print(event.stored_m3, event.ponded_m3, event.outflow_m3)
```

Coordinates must lie within the supplied landscape; these example locations
assume Stovring inputs. Capacity vectors follow their registration's input row
order. `simulate` accepts the same budgets and exposes hidden storage through
`last_stored_volume_m3` and `last_simulation.stored_volume_m3`.

`engine.save(path)` writes a graph-only engine to a file and
`Aquagraph.load(path)` reads it back, as freshly prepared, without the latest
event or the replay buffers, so each worker of a training run loads the engine
instead of preparing it. Engines with rasters are not saved. The file is a
pickle: load only files you wrote. `load` refuses a file written with another
`aquagraph.model.SAVE_FORMAT`; save again after changing the model code.
Engines saved before hydrology-aware AOI selection, pond-intervention support, point-only observations or permanently dry-point pruning
must be prepared and saved again. When a caller caches engines by run ID, use a
new ID to rebuild with the current save format.

`depth_dtype` is the dtype of every depth the engine stores or returns
(`depression_map.depth_at_spill_m`, rasters, observation vectors): `np.float32`
(the default) or `np.float16`, which halves their memory. Each depth is
computed in float64 and rounded once. A float16 depth keeps about three
significant digits (1 mm steps near 1 m, 8 mm near 8 m), and 65 520 m or more
overflows (`FloatingPointError`). Sum float16 depths with `dtype=np.float64`.
A raster `simulate` call needs one output array of memory plus an 8 MB buffer.

Initialization reads and validates inputs; later storms do not reread them.
Invalid or uncovered observations raise errors rather than silently becoming
dry. Raster output uses metres, zero for valid dry cells and NaN for NoData or omitted cells.

## Scope and limitations

This is a volume-based approximation of peak flooding, not a time-stepped
hydrodynamic model. It does not calculate velocities, travel times, ponds
emptying or pipe hydraulics. Rainfall amount is supplied by the
caller; event probabilities and return periods are outside the model.

Supply a DEM covering relevant upstream catchments and connected ponds.
Its outer edges are open outlets and source-raster NoData is a barrier.
Physically cropping the source DEM changes the modeled hydrology;
`simulation_boundaries` instead selects dependencies from that full terrain.
