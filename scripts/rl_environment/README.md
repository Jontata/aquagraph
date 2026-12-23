# RL environment for stormwater interventions

This is a rough reinforcement-learning environment. Each simulated year a random agent builds
interventions, one storm falls, and a single Aquagraph call scores every road by its water depth. Aquagraph's
intervention API is designed against it, and it doubles as the benchmark: run it before and after a change to see
what a step costs.

## Run

You need the fetched data (`python scripts/fetch all`), the paved layer (`python scripts/fetch orthophoto` and
`python scripts/preprocess paved`), the priced buildings (`python scripts/preprocess buildings`) and a finished DEM,
which `scripts/preprocess/dem.py::write_dem` writes: terrain with roofs merged and culverts burned.

```bash
uv run --no-project --with-editable . --with pyogrio python scripts/rl_environment DEM --episodes 2
uv run --no-project --with-editable . --with pyogrio python scripts/rl_environment DEM --steps 5 --profile
# prepare once and save, then load in 10 worker processes
uv run --no-project --with-editable . --with pyogrio python scripts/rl_environment DEM --save-engine ENGINE.pkl
uv run --no-project --with-editable . --with pyogrio --with psutil python scripts/rl_environment DEM --engine ENGINE.pkl --workers 10
```

| Option           | Default        | Meaning                                                                 |
| ---------------- | -------------- | ----------------------------------------------------------------------- |
| `--episodes`     | 1              | Episodes to run                                                         |
| `--steps`        | 77             | Years per episode                                                       |
| `--district-ha`  | 20             | Smallest catchment of a district                                        |
| `--focus-km`     | 6.5            | Side of the square whose roads are sites and observations               |
| `--focus-centre` | 550960 6304250 | EPSG:25832 centre of that square: the middle of the town's zones        |
| `--seed`         | 0              | Seeds the storms and the agent                                          |
| `--save-engine`  | none           | Prepare the engine and save it, with its manifest, to this new file     |
| `--engine`       | none           | Load the engine saved with `--save-engine` instead of preparing it      |
| `--workers`      | 0              | Run the episodes in this many spawned processes (needs `--engine`)      |
| `--profile`      | off            | Also print the 25 functions with the most cumulative time               |

Profiling slows every call several-fold, so compare timings from runs without `--profile`.

As in a training setup, the engine is built once and only loaded afterwards. `--save-engine` writes it with a
manifest, `ENGINE.pkl.json`: the DEM file's name, size and modification time, and a digest of the runoff settings and
every input layer, site and point. It never overwrites a file, so build a new one after new data or a model change
(curve numbers are saved with the engine). `--engine` refuses a file whose manifest differs from this run's. `--workers N` loads the engine in
N `spawn`ed processes, like a vectorised trainer's workers; worker i seeds with `--seed` + 2i, so worker 0 repeats
the in-process run. It needs `psutil`.

## What it simulates

Aquagraph routes water over the whole DEM, but interventions and observations are limited to the roads in a focus
square that covers the town. Every GeoDanmark road surface in that square can hold every intervention type.

The agent acts on districts. A district is a set of catchments that spill into one another: catchments are gathered
downstream, first into the depression they merge with and then to where full depressions spill, until the district's catchment
reaches `--district-ha`. An intervention's effect therefore stays mostly inside its district. Each year the agent
picks one intervention type, or none, for each district, and that type is (re)built on all of the district's roads.
The random agent builds in 2 % of the districts per year.

Each type has a capacity, a cost, a yearly upkeep, a lifetime and an intake, and its capacity decays linearly to zero
over the lifetime. Every road surface is an Aquagraph capture site. Flow-through types keep the water crossing the road
up to their capacity: rain on it, runoff from upstream and spill from full depressions upstream. Footprint types keep only
the runoff generated on the road's own cells, up to a capacity depth of capacity over area.

| Type                 | Unit             | Capacity | Cost        | Upkeep per year | Lifetime | Intake       |
| -------------------- | ---------------- | -------- | ----------- | --------------- | -------- | ------------ |
| Bioretention planter | per 30 m of road | 2 m³     | 14 312 DKK  | 24 DKK          | 40 years | flow-through |
| Soakaway             | per road         | 5.4 m³   | 7 273 DKK   | 1.94 DKK        | 30 years | flow-through |
| Storage tank         | per road         | 15 m³    | 104 896 DKK | 5.4 DKK         | 50 years | flow-through |
| Permeable pavement   | per m²           | 0.105 m³ | 996 DKK     | 0.64 DKK        | 40 years | footprint    |

One storm falls each year. Its return period, between 1 and 100 years, is drawn with probability proportional to
1/RP. The rainfall depth then comes from a Gumbel distribution for that return period and the year's climate period
(Klimaatlas, RCP4.5), rounded to 4 mm and kept between 4 and 160 mm.

Water depth is read at points every 10 m along the road centrelines, and a road's depth is the maximum over its
points. The agent observes the sum of road depths in each district.

Buildings in the focus square that BBR (the building register) puts a price on are also observed. Each
building's footprint is buffered by 0.8 m and the footprint, and any intersecting neighbouring roofs, are then cut out
of the band; the band's remaining ground cell centres are sampled, except NoData cells and cells lowered by a culvert
cut. A building whose band leaves the DEM or keeps no samples is dropped. A building counts as flooded once at least 5 % of its samples
reach 20 cm of depth, and its damage is then counted in full: the BBR built area times the OS2 rate of its use, or a
flat amount for garages, sheds and annexes. Footprints without a completed BBR building count nothing.

Some buildings are newer than the lidar survey behind the DEM. The DEM has open ground where they stand, so water flows
through them. They are left out of the damage and reported in the setup line as `unmodelled_buildings` and
`unmodelled_exposure_dkk`.

The reward is minus the cost of disruption (1 000 DKK per metre of road deeper than 0.3 m, where cars stop),
building damage, construction and maintenance, in million DKK.

## Output

The script prints JSON lines: first the setup (roads, points, districts, buildings, building samples, buildings
dropped, unmodelled buildings and their value), then each episode's totals (reward, mean rainfall, impassable road-km,
captured volume, construction cost, flooded buildings, building damage), and last the wall time per section, with count, total, median and 95th
percentile. With `--workers`, each episode line names its worker, and the last line also lists, per worker, its
memory after loading the engine and at the end and its own section times.

| Section          | What it times                                                     |
| ---------------- | ----------------------------------------------------------------- |
| `load_inputs`    | Reading the layers, building road surfaces and observation points |
| `manifest`       | Digesting the inputs, sites and points (with an engine option)    |
| `prepare_engine` | Preparing Aquagraph and compiling the capture sites and observations |
| `save_engine`    | Writing the engine and its manifest (`--save-engine`)             |
| `load_engine`    | Loading the saved engine and checking its manifest (`--engine`, and in each worker) |
| `districts`      | Mapping roads to catchments and grouping districts                |
| `workers`        | Starting the workers and waiting for all their episodes (`--workers`) |
| `episode`        | One episode                                                       |
| `step`           | One year: building, the storm, scoring                            |
| `evaluate`       | The Aquagraph call within a step (`Aquagraph.evaluate`)           |

Timings measured on 18 December 2026, with capture sites and `Aquagraph.evaluate`, and before with road capture
and `Aquagraph.simulate`:

| Area                   | Roads | Points | Districts | API               | `prepare_engine` | `evaluate` median | 95th percentile |
| ---------------------- | ----- | ------ | --------- | ----------------- | ---------------- | ----------------- | --------------- |
| 2 × 2 km fixture       | 1 306 | 8 512  | 32        | capture sites     | 11 s             | 1.0 ms            | 1.8 ms          |
| 2 × 2 km fixture       | 1 306 | 8 512  | 32        | before            | 10 s             | 70 ms             | 82 ms           |
| 14 × 14 km, 6 km focus | 4 222 | 33 043 | 153       | capture sites     | 546 s            | 29 ms             | 75 ms           |
| 14 × 14 km, 6 km focus | 4 222 | 33 043 | 153       | before            | 468 s            | 2.7 s             | 4.6 s           |

`evaluate` replays the storm on the compiled graph; its time grows with the rainfall depth, because more ponds fill
and spill. Runoff is cached per rainfall depth, so a depth's first storm costs a little more. On 14 × 14 km the run
peaks at 24.0 GB.

## Changing it

| File               | Change it to                                                |
| ------------------ | ----------------------------------------------------------- |
| `flood_model.py`   | Change how Aquagraph is called (the only Aquagraph calls), or what the engine manifest covers |
| `environment.py`   | Change the reward, the observation or what an action does  |
| `episodes.py`      | Change the agent or what an episode reports                 |
| `workers.py`       | Change how the worker processes start or what they report   |
| `districts.py`     | Change the action units                                     |
| `interventions.py` | Change intervention types and their parameters              |
| `storms.py`        | Change the storm draw                                       |
| `daily_rain_runoff.yaml` | Change the runoff curves, which suit the daily rain of `storms.py` |
| `landscape.py`     | Change the sites, the observation points, building sampling or the focus area |
| `timing.py`        | Time a new section (`with timings("name"):`)                |

`flood_model.py` states what the environment needs from Aquagraph. Each road surface is registered once as a
capture site. Each step then sums the capacity per (type, road) by intake, passes one rainfall depth with a
flow-through and a footprint capacity per road to `Aquagraph.evaluate`, and gets back the depth per observation point
and the captured volume.

## Limitations

- Storms are daily depths, so sewered surfaces only produce runoff above 45 mm (`daily_rain_runoff.yaml`). This converts
  daily rain to sewer overflow at the same return period. It is not calibrated and does not describe a single storm.
- A road's capacity in each catchment it crosses is one lumped store where the most water crosses the road; a long
  road's planters capture as if they all sat at that point. Types with the same intake on one road add up.
- Tanks take the water crossing their road, as the original environment assumed; tanks fed by connected roofs are
  not modelled.
- When two neighbouring ponds both fill and merge, the one with the lower catchment ID spills into the other first,
  so the planters on that path, not on the reverse one, see the water. The model has no time to say which fills
  first.
- The road term of the reward is a placeholder: every road counts the same, and there is no traffic model or damage
  curve. Building damage is all or nothing per building, and buildings missing from the DEM
  are not counted.
- There is one road network with every type allowed on every road, one permeable-pavement variant and a fixed
  climate scenario.
