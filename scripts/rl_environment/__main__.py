"""A rough RL environment for stormwater interventions, driven by a random agent and timed.

    python scripts/rl_environment DEM [--episodes 1] [--steps 77] [--district-ha 20] [--focus-km 6.5]
                                      [--focus-centre X Y] [--seed 0] [--save-engine PATH | --engine PATH]
                                      [--workers N] [--profile]

DEM is a finished elevation raster (roofs merged, culverts burned; see scripts/preprocess). Without an engine option
the engine is prepared for this run. Prints the setup, each episode's totals and the wall time per section as JSON
lines. See README.md for the options.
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
from episodes import run_episodes
from flood_model import engine_manifest, load_engine, prepare_engine, road_catchments, save_engine
from landscape import (
    TOWN_CENTRE, deck_cuts_m, focus_buildings, focus_roads, load_inputs, load_priced_buildings,
    observation_points, sample_building_bands,
)
from timing import Timings


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dem", type=Path)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=77, help="years per episode")
    parser.add_argument("--district-ha", type=float, default=20, help="smallest district catchment")
    parser.add_argument("--focus-km", type=float, default=6.5, help="side of the square holding the sites")
    parser.add_argument("--focus-centre", nargs=2, type=float, default=TOWN_CENTRE, metavar=("X", "Y"),
                        help="EPSG:25832 centre of the focus square, default: the town")
    parser.add_argument("--seed", type=int, default=0)
    engine = parser.add_mutually_exclusive_group()
    engine.add_argument("--save-engine", type=Path, help="prepare the engine and save it to this new file")
    engine.add_argument("--engine", type=Path, help="load the engine saved with --save-engine")
    parser.add_argument("--workers", type=int, default=0, help="spawned worker processes, 0 runs in this one")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.save_engine is not None and args.save_engine.exists():
        parser.error(f"{args.save_engine} exists; save to a new path.")
    if args.engine is not None and not args.engine.exists():
        parser.error(f"{args.engine} does not exist; build it first with --save-engine.")
    if args.workers and args.engine is None:
        parser.error("--workers needs --engine.")
    if args.workers and args.profile:
        parser.error("--profile does not work with --workers.")
    return args


def main():
    args = parse_args()
    timings = Timings()
    with timings("load_inputs"):
        inputs, centrelines, grid = load_inputs(args.dem)
        roads = focus_roads(centrelines, grid, args.focus_km, args.focus_centre)
        points, point_roads = observation_points(roads)
        deck_cuts = deck_cuts_m(points, args.dem)
        buildings = focus_buildings(load_priced_buildings(args.dem), args.focus_km, args.focus_centre)
        unmodelled = buildings[~buildings.has_wall]
        buildings = buildings[buildings.has_wall]
        building_points, building_index = sample_building_bands(buildings, args.dem, inputs.buildings)
        kept = np.unique(building_index)
        buildings_dropped = len(buildings) - len(kept)
        buildings = buildings.iloc[kept].reset_index(drop=True)
        building_index = np.searchsorted(kept, building_index)
        observations = pd.concat([points, building_points], ignore_index=True)
    manifest = None
    if args.engine is not None or args.save_engine is not None:
        with timings("manifest"):
            manifest = engine_manifest(inputs, roads, observations)
    if args.engine is not None:
        with timings("load_engine"):
            engine = load_engine(args.engine, manifest)
    else:
        with timings("prepare_engine"):
            engine = prepare_engine(inputs, roads, observations)
        if args.save_engine is not None:
            with timings("save_engine"):
                save_engine(engine, args.save_engine, manifest)
    with timings("districts"):
        road_districts, district_count = district_of_roads(
            engine.capacity_graph, road_catchments(engine, len(roads)), args.district_ha * 1e4,
        )
    print(json.dumps({
        "dem": args.dem.name, "roads": len(roads), "points": len(points), "districts": district_count,
        "roads_in_districts": int((road_districts >= 0).sum()),
        "buildings": len(buildings), "building_samples": len(building_points),
        "buildings_dropped": buildings_dropped,
        "unmodelled_buildings": len(unmodelled), "unmodelled_exposure_dkk": unmodelled.damage_dkk.sum(),
    }), flush=True)

    environment_args = (roads, point_roads, deck_cuts, road_districts, district_count, buildings, building_index)
    if args.workers:
        from workers import run_workers  # psutil is only needed here

        with timings("workers"):
            results = run_workers(
                args.workers, args.engine, manifest, environment_args, args.episodes, args.steps, args.seed,
            )
        for result in results:
            for row in result.pop("episodes"):
                print(json.dumps(row), flush=True)
        print(json.dumps({"timings": timings.summary(), "workers": results}), flush=True)
        return

    environment = InterventionEnvironment(engine, *environment_args, timings, args.seed)
    profiler = cProfile.Profile()
    with profiler if args.profile else nullcontext():
        for row in run_episodes(environment, args.episodes, args.steps, args.seed, timings):
            print(json.dumps(row), flush=True)
    print(json.dumps({"timings": timings.summary()}), flush=True)
    if args.profile:
        pstats.Stats(profiler, stream=sys.stdout).sort_stats("cumulative").print_stats(25)


if __name__ == "__main__":
    main()
