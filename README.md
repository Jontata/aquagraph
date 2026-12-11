# aquagraph

Proposed interface for a terrain-based, fill-spill-merge flood engine supplying water-depth maps to MAAT.
The constructor works and stores input paths. Terrain preprocessing, rainfall simulation, intervention handling
are not implemented yet; `simulate` raises `NotImplementedError`. MAAT's in-memory NumPy-to-Hazard adapter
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
    topography="data/elevation/terrain.tif",
    land_cover="data/land_surface/geodanmark.gpkg",
    soil_properties="data/land_surface/soil_jb2019.geojson",
    runoff_functions="data/runoff_functions.yaml",
)
depth_m = engine.simulate(rainfall_mm=52.0)
```

Topography, land cover and soil are fetched files (see [Data](#data)). The constructor stores them as `pathlib.Path` objects without
reading or checking the files yet; paths are relative to the process working directory unless absolute. The optional
`simulation_boundaries` and `runoff_functions` paths default to `None`. The example currently stops at `simulate`, whose declared return
type is a float32 NumPy array, not `None`. Interventions are not part of its signature yet.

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