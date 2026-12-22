"""The random agent's episodes: one action per year, and each episode's totals."""

import numpy as np
import pandas as pd

from interventions import INTERVENTIONS

ACTION_PROBABILITY = 0.02


def random_action(rng, district_count):
    """A random type in ACTION_PROBABILITY of the districts, -1 (nothing) in the rest."""
    acting = rng.random(district_count) < ACTION_PROBABILITY
    return np.where(acting, rng.integers(len(INTERVENTIONS), size=district_count), -1)


def run_episodes(environment, episodes, steps, seed, timings):
    """Yields each episode's totals."""
    policy = np.random.default_rng(seed + 1)
    for episode in range(episodes):
        environment.reset()
        rewards, infos = [], []
        with timings("episode"):
            for _ in range(steps):
                with timings("step"):
                    _, reward, info = environment.step(random_action(policy, environment.district_count))
                rewards.append(reward)
                infos.append(info)
        years = pd.DataFrame(infos)
        yield {
            "episode": episode, "reward_mdkk": round(sum(rewards), 2),
            "mean_rainfall_mm": round(years.rainfall_mm.mean(), 1),
            "impassable_road_km": round(years.impassable_m.sum() / 1000, 1),
            "captured_m3": round(years.captured_m3.sum()),
            "construction_mdkk": round(years.construction_dkk.sum() / 1e6, 2),
            "flooded_buildings": round(years.flooded_buildings.sum()),
            "building_damage_mdkk": round(years.building_damage_dkk.sum() / 1e6, 2),
        }
