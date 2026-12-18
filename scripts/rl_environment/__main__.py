"""A rough RL environment for stormwater interventions, driven by a random agent and timed.

    python scripts/rl_environment DEM [--episodes 1] [--steps 77] [--district-ha 20] [--focus-km 6.5]
                                      [--focus-centre X Y] [--seed 0] [--profile]

DEM is a finished elevation raster (roofs merged, culverts burned; see scripts/preprocess). Prints the setup, each
episode's totals and the wall time per section as JSON lines; --profile adds the 25 functions with the most
cumulative time over all episodes. See README.md.
"""

import argparse
import cProfile
import json
import pstats
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from districts import district_of_roads
from environment import InterventionEnvironment
from flood_model import prepare_engine, road_watersheds
from interventions import INTERVENTIONS
from landscape import TOWN_CENTRE, focus_roads, load_inputs, observation_points
from timing import Timings

ACTION_PROBABILITY = 0.02


def random_action(rng, district_count):
    """A random type in ACTION_PROBABILITY of the districts, -1 (nothing) in the rest."""
    acting = rng.random(district_count) < ACTION_PROBABILITY
    return np.where(acting, rng.integers(len(INTERVENTIONS), size=district_count), -1)


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("dem", type=Path)
parser.add_argument("--episodes", type=int, default=1)
parser.add_argument("--steps", type=int, default=77, help="years per episode")
parser.add_argument("--district-ha", type=float, default=20, help="smallest district catchment")
parser.add_argument("--focus-km", type=float, default=6.5, help="side of the square holding the sites")
parser.add_argument("--focus-centre", nargs=2, type=float, default=TOWN_CENTRE, metavar=("X", "Y"),
                    help="EPSG:25832 centre of the focus square, default: the town")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--profile", action="store_true")
args = parser.parse_args()

timings = Timings()
with timings("load_inputs"):
    inputs, centrelines, grid = load_inputs(args.dem)
    roads = focus_roads(centrelines, grid, args.focus_km, args.focus_centre)
    points, point_roads = observation_points(roads)
with timings("prepare_engine"):
    engine = prepare_engine(inputs, roads, points)
with timings("districts"):
    road_districts, district_count = district_of_roads(
        engine.capacity_graph, road_watersheds(engine, len(roads)), args.district_ha * 1e4,
    )
print(json.dumps({
    "dem": args.dem.name, "roads": len(roads), "points": len(points), "districts": district_count,
    "roads_in_districts": int((road_districts >= 0).sum()),
}), flush=True)

environment = InterventionEnvironment(engine, roads, point_roads, road_districts, district_count, timings, args.seed)
policy = np.random.default_rng(args.seed + 1)
profiler = cProfile.Profile()
with profiler if args.profile else nullcontext():
    for episode in range(args.episodes):
        environment.reset()
        rewards, infos = [], []
        with timings("episode"):
            for _ in range(args.steps):
                with timings("step"):
                    _, reward, info = environment.step(random_action(policy, district_count))
                rewards.append(reward)
                infos.append(info)
        years = pd.DataFrame(infos)
        print(json.dumps({
            "episode": episode, "reward_mdkk": round(sum(rewards), 2),
            "mean_rainfall_mm": round(years.rainfall_mm.mean(), 1),
            "impassable_road_km": round(years.impassable_m.sum() / 1000, 1),
            "captured_m3": round(years.captured_m3.sum()),
            "construction_mdkk": round(years.construction_dkk.sum() / 1e6, 2),
        }), flush=True)
print(json.dumps({"timings": timings.summary()}), flush=True)
if args.profile:
    pstats.Stats(profiler, stream=sys.stdout).sort_stats("cumulative").print_stats(25)
