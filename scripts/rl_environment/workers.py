"""Episodes in spawned processes that each load the saved engine, like a vectorised trainer's workers.

Worker i seeds with seed + 2i (its agent with + 1), so worker 0 repeats the in-process run.
"""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import psutil

from environment import InterventionEnvironment
from episodes import run_episodes
from flood_model import load_engine
from timing import Timings


def run_workers(count, engine_path, manifest, environment_args, episodes, steps, seed):
    job = partial(_run_worker, engine_path, manifest, environment_args, episodes, steps, seed)
    with ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(job, range(count)))


def _run_worker(engine_path, manifest, environment_args, episodes, steps, seed, worker):
    timings = Timings()
    with timings("load_engine"):
        engine = load_engine(engine_path, manifest)
    after_load_gb = _rss_gb()
    worker_seed = seed + 2 * worker
    environment = InterventionEnvironment(engine, *environment_args, timings, worker_seed)
    rows = [{"worker": worker, **row} for row in run_episodes(environment, episodes, steps, worker_seed, timings)]
    return {
        "worker": worker, "episodes": rows, "rss_after_load_gb": after_load_gb, "rss_end_gb": _rss_gb(),
        "timings": timings.summary(),
    }


def _rss_gb():
    return round(psutil.Process().memory_info().rss / 1e9, 3)
