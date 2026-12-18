"""Intervention types with their capacities, costs, lifetimes and intake, and how many units fit on each road."""

import numpy as np
import pandas as pd

UNIT_COUNTS = {
    "30 m of road": lambda roads: roads.length_m // 30,
    "road": lambda roads: np.ones(len(roads)),
    "m2": lambda roads: roads.surface_area,
}
INTERVENTIONS = pd.DataFrame.from_records([
    ("bioretention_planters", "30 m of road", 2.0, 14312.0, 24.0, 40, "flow_through"),
    ("soakaway", "road", 5.4, 7273.0, 1.94, 30, "flow_through"),
    ("storage_tank", "road", 15.0, 104896.0, 5.4, 50, "flow_through"),
    ("permeable_pavement", "m2", 0.105, 995.77, 0.635, 40, "footprint"),
], columns=["name", "unit", "m3_per_unit", "dkk_per_unit", "dkk_per_unit_year", "lifetime_years", "intake"])


def unit_counts(roads):
    """Units of each type on each road, shape (types, roads)."""
    return np.array([UNIT_COUNTS[unit](roads) for unit in INTERVENTIONS.unit], dtype=float)
