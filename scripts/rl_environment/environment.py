"""One episode is a sequence of years; each year the agent builds, one storm falls, and the roads are scored."""

import numpy as np

from flood_model import evaluate
from interventions import INTERVENTIONS, unit_counts
from storms import draw_rainfall_mm

IMPASSABLE_DEPTH_M = 0.3
DKK_PER_IMPASSABLE_ROAD_M = 1000.0


class InterventionEnvironment:
    """An action is one intervention index per district, -1 for none; the type is (re)built on all its roads.

    Reward: minus the cost of disruption (roads deeper than IMPASSABLE_DEPTH_M), construction and maintenance, in
    million DKK. Built capacity decays linearly to zero over the type's lifetime. The observation is the sum of
    road depths per district. Depths on roads crossing a culvert cut are measured from the deck.
    """

    def __init__(self, engine, roads, point_roads, deck_cuts, road_districts, district_count, timings, seed):
        self.engine, self.timings = engine, timings
        self.point_roads, self.road_districts, self.district_count = point_roads, road_districts, district_count
        self.deck_cuts = deck_cuts
        self.length_m = roads.length_m.to_numpy()
        self.units = unit_counts(roads)
        columns = ("m3_per_unit", "dkk_per_unit_year", "lifetime_years")
        self.m3_per_unit, self.dkk_per_unit_year, self.lifetime_years = (
            INTERVENTIONS[column].to_numpy()[:, None] for column in columns
        )
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.year = 0
        self.built_year = np.full(self.units.shape, -np.inf)
        return np.zeros(self.district_count)

    def step(self, action):
        construction_dkk = self._build(action)
        efficiency = np.clip(1 - (self.year - self.built_year) / self.lifetime_years, 0, 1)
        maintenance_dkk = (self.dkk_per_unit_year * self.units * (efficiency > 0)).sum()
        rainfall_mm = draw_rainfall_mm(self.rng, self.year)
        with self.timings("evaluate"):
            point_depths, captured_m3 = evaluate(self.engine, rainfall_mm, self.m3_per_unit * self.units * efficiency)
        depths = np.zeros(len(self.length_m))
        np.maximum.at(depths, self.point_roads, np.maximum(point_depths - self.deck_cuts, 0))
        impassable_m = self.length_m[depths > IMPASSABLE_DEPTH_M].sum()
        reward = -(DKK_PER_IMPASSABLE_ROAD_M * impassable_m + construction_dkk + maintenance_dkk) / 1e6
        self.year += 1
        in_district = self.road_districts >= 0
        observation = np.bincount(self.road_districts[in_district], depths[in_district], self.district_count)
        info = {"rainfall_mm": rainfall_mm, "impassable_m": impassable_m, "captured_m3": captured_m3,
                "construction_dkk": construction_dkk}
        return observation, reward, info

    def _build(self, action):
        """(Re)build each chosen type on all roads of its district; returns the construction cost."""
        cost_dkk = 0.0
        for district, kind in enumerate(action):
            if kind >= 0:
                roads = self.road_districts == district
                self.built_year[kind, roads] = self.year
                cost_dkk += INTERVENTIONS.dkk_per_unit[kind] * self.units[kind, roads].sum()
        return cost_dkk
