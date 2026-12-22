"""One episode is a sequence of years; each year the agent builds, one storm falls, and the roads are scored."""

import numpy as np

from flood_model import evaluate
from interventions import INTERVENTIONS, unit_counts
from storms import draw_rainfall_mm

IMPASSABLE_DEPTH_M = 0.3
DKK_PER_IMPASSABLE_ROAD_M = 1000.0
DKK_PER_BUILDING_M2 = 1257.0  # footprint area stands in for BBR built area, at the OS2 residential rate
FLOODED_DEPTH_M = np.float32(0.20)
FLOODED_SHARE = 0.05


def flooded_share(building_index, depths, sample_counts):
    """Share of each building's ground samples that reach FLOODED_DEPTH_M."""
    flooded_counts = np.bincount(building_index[depths >= FLOODED_DEPTH_M], minlength=len(sample_counts))
    return flooded_counts / sample_counts


def flooded_mask(building_index, depths, sample_counts):
    """Buildings where at least FLOODED_SHARE of ground samples reach FLOODED_DEPTH_M (maat's 5% rule)."""
    return flooded_share(building_index, depths, sample_counts) >= FLOODED_SHARE


class InterventionEnvironment:
    """An action is one intervention index per district, -1 for none; the type is (re)built on all its roads.

    Reward: minus the cost of disruption (roads deeper than IMPASSABLE_DEPTH_M), building damage, construction and
    maintenance, in million DKK. A building counts as flooded (maat's 5% rule) once at least FLOODED_SHARE of its
    ground samples reach FLOODED_DEPTH_M, and its damage is then counted in full. Built capacity decays linearly to
    zero over the type's lifetime. The observation is the sum of road depths per district. Depths on roads crossing
    a culvert cut are measured from the deck.
    """

    def __init__(self, engine, roads, point_roads, deck_cuts, road_districts, district_count,
                 buildings, building_index, timings, seed):
        self.engine, self.timings = engine, timings
        self.point_roads, self.road_districts, self.district_count = point_roads, road_districts, district_count
        self.deck_cuts = deck_cuts
        self.length_m = roads.length_m.to_numpy()
        self.units = unit_counts(roads)
        columns = ("m3_per_unit", "dkk_per_unit_year", "lifetime_years")
        self.m3_per_unit, self.dkk_per_unit_year, self.lifetime_years = (
            INTERVENTIONS[column].to_numpy()[:, None] for column in columns
        )
        self.building_index = building_index
        self.building_losses_dkk = buildings.geometry.area.to_numpy() * DKK_PER_BUILDING_M2
        self.sample_counts = np.bincount(building_index, minlength=len(buildings))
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
        road_depths, building_depths = point_depths[:len(self.deck_cuts)], point_depths[len(self.deck_cuts):]
        depths = np.zeros(len(self.length_m))
        np.maximum.at(depths, self.point_roads, np.maximum(road_depths - self.deck_cuts, 0))
        impassable_m = self.length_m[depths > IMPASSABLE_DEPTH_M].sum()
        flooded = flooded_mask(self.building_index, building_depths, self.sample_counts)
        building_damage_dkk = self.building_losses_dkk[flooded].sum()
        reward = -(DKK_PER_IMPASSABLE_ROAD_M * impassable_m + building_damage_dkk
                   + construction_dkk + maintenance_dkk) / 1e6
        self.year += 1
        in_district = self.road_districts >= 0
        observation = np.bincount(self.road_districts[in_district], depths[in_district], self.district_count)
        info = {"rainfall_mm": rainfall_mm, "impassable_m": impassable_m, "captured_m3": captured_m3,
                "construction_dkk": construction_dkk, "flooded_buildings": int(flooded.sum()),
                "building_damage_dkk": building_damage_dkk}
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
