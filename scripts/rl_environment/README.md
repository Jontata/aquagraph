# RL environment for stormwater interventions

This is a rough reinforcement-learning environment. Each simulated year a random agent builds
interventions, one storm falls, and a single Aquagraph call scores every road by its water depth. Aquagraph's
intervention API is designed against it, and it doubles as the benchmark: run it before and after a change to see
what a step costs.

## Run

You need the fetched data (`python scripts/fetch all`) and a finished DEM, which `scripts/preprocess/dem.py::write_dem`
writes: terrain with roofs merged and culverts burned.

```bash
uv run --no-project --with-editable . --with pyogrio python scripts/rl_environment DEM --episodes 2
uv run --no-project --with-editable . --with pyogrio python scripts/rl_environment DEM --steps 5 --profile
```

| Option          | Default | Meaning                                                              |
| --------------- | ------- | -------------------------------------------------------------------- |
| `--episodes`    | 1       | Episodes to run                                                      |
| `--steps`       | 77      | Years per episode                                                    |
| `--district-ha` | 20      | Smallest catchment of a district                                     |
| `--focus-km`    | 6       | Side of the centred square whose roads are sites and observations    |
| `--seed`        | 0       | Seeds the storms and the agent                                       |
| `--profile`     | off     | Also print the 25 functions with the most cumulative time            |

Profiling slows every call several-fold, so compare timings from runs without `--profile`.

## What it simulates

Aquagraph routes water over the whole DEM, but interventions and observations are limited to the roads in a centred
focus square that covers the town. Every GeoDanmark road surface in that square can hold every intervention type.

The agent acts on districts. A district is a group of watersheds that drain together: watersheds are gathered
downstream, first into the pool they merge with and then to where full pools spill, until the group's catchment
reaches `--district-ha`. An intervention's effect therefore stays mostly inside its district. Each year the agent
picks one intervention type, or none, for each district, and that type is (re)built on all of the district's roads.
The random agent builds in 2 % of the districts per year.

Each type has a capacity, a cost, a yearly upkeep and a lifetime, and its capacity decays linearly to zero over the
lifetime.

| Type                 | Unit             | Capacity | Cost        | Upkeep per year | Lifetime |
| -------------------- | ---------------- | -------- | ----------- | --------------- | -------- |
| Bioretention planter | per 30 m of road | 2 m³     | 14 312 DKK  | 24 DKK          | 40 years |
| Soakaway             | per road         | 5.4 m³   | 7 273 DKK   | 1.94 DKK        | 30 years |
| Storage tank         | per road         | 15 m³    | 104 896 DKK | 5.4 DKK         | 50 years |
| Permeable pavement   | per m²           | 0.105 m³ | 996 DKK     | 0.64 DKK        | 40 years |

One storm falls each year. Its return period, between 1 and 100 years, is drawn with probability proportional to
1/RP. The rainfall depth then comes from a Gumbel distribution for that return period and the year's climate period
(Klimaatlas, RCP4.5), rounded to 4 mm and kept between 4 and 160 mm.

Water depth is read at points every 10 m along the road centrelines, and a road's depth is the maximum over its
points. The agent observes the sum of road depths in each district. The reward is minus the cost of disruption
(1 000 DKK per metre of road deeper than 0.3 m, where cars stop), construction and maintenance, in million DKK.

## Output

The script prints JSON lines: first the setup (roads, points, districts), then each episode's totals (reward, mean
rainfall, impassable road-km, captured volume, construction cost), and last the wall time per section, with count,
total, median and 95th percentile.

| Section          | What it times                                                     |
| ---------------- | ----------------------------------------------------------------- |
| `load_inputs`    | Reading the layers, building road surfaces and observation points |
| `prepare_engine` | Preparing Aquagraph and registering sites and observations        |
| `districts`      | Mapping roads to watersheds and grouping districts                |
| `episode`        | One episode                                                       |
| `step`           | One year: building, the storm, scoring                            |
| `evaluate`       | The Aquagraph call within a step                                  |

Timings measured on 18 December 2026 with today's API:

| Area                   | Roads | Points | Districts | `prepare_engine` | `evaluate` median | 95th percentile |
| ---------------------- | ----- | ------ | --------- | ---------------- | ----------------- | --------------- |
| 2 × 2 km fixture       | 1 306 | 8 512  | 32        | 10 s             | 70 ms             | 82 ms           |
| 14 × 14 km, 6 km focus | 4 222 | 33 043 | 153       | 468 s            | 2.7 s             | 4.6 s           |

A profile splits `evaluate` about evenly between runoff generation and the replay of the water through the graph.

## Changing it

| File               | Change it to                                                |
| ------------------ | ----------------------------------------------------------- |
| `flood_model.py`   | Switch to a new intervention API (the only Aquagraph calls) |
| `environment.py`   | Change the reward, the observation or what an action does  |
| `districts.py`     | Change the action units                                     |
| `interventions.py` | Change intervention types and their parameters              |
| `storms.py`        | Change the storm draw                                       |
| `landscape.py`     | Change the sites, the observation points or the focus area  |
| `timing.py`        | Time a new section (`with timings("name"):`)                |

`flood_model.py` states what the environment needs from Aquagraph. Each intervention type is registered once on
each road surface. Each step then passes one rainfall depth and a capacity per (type, road) site, and gets back the
depth per observation point and the captured volume.

## Limitations

- Today's API only has `RoadCapture`, which takes one capacity per road and captures only runoff generated on that
  road's own street cells. The types' capacities are summed per road, and no intervention takes water flowing in
  from upstream.
- The reward is a placeholder. Every road counts the same, and there is no traffic model or damage curve.
- There is one road network with every type allowed on every road, one permeable-pavement variant and a fixed
  climate scenario.
