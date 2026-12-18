"""The only module that calls Aquagraph: preparing the engine and evaluating one storm for a layout.

What the environment needs from Aquagraph:
- sites registered once: every road surface, plus observation points;
- per step: one rainfall depth and a capacity per (type, road), 0 where nothing is built;
- results: the water depth per observation point and the captured volume.
Each type's intake decides where its capacity goes: flow-through types keep the water crossing the road (its own
runoff, runoff from upstream, spill from upstream pools), footprint types only the runoff generated on it.
"""

import numpy as np
import pandas as pd

from aquagraph import Aquagraph
from interventions import INTERVENTIONS


def prepare_engine(inputs, roads, points):
    sites = roads[["surface_area", "geometry"]]
    return Aquagraph(inputs, observations=points, capture_sites=sites, retain_raster=False)


def road_watersheds(engine, road_count):
    """The retained watershed holding most of each road's cells, 0 where none does."""
    sites = engine.capture_sites
    cells = pd.DataFrame({"road": sites.element_sites, "leaf": sites.elements.leaf_ids, "area": sites.element_areas_m2})
    main_leaf = cells.sort_values("area").groupby("road")["leaf"].last()
    leaf = np.zeros(road_count, int)
    leaf[main_leaf.index.to_numpy()] = main_leaf.to_numpy()
    return leaf


def evaluate(engine, rainfall_mm, capacity_m3):
    """Depth per observation point and captured volume for one storm, given a capacity per (type, road)."""
    intake = INTERVENTIONS.intake.to_numpy()
    result = engine.evaluate(
        rainfall_mm,
        flow_through_m3=capacity_m3[intake == "flow_through"].sum(axis=0),
        footprint_m3=capacity_m3[intake == "footprint"].sum(axis=0),
    )
    return result.depths_m, result.captured_m3
