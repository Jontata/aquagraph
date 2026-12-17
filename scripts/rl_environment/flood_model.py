"""The only module that calls Aquagraph: preparing the engine and evaluating one storm for a layout.

What the environment needs from Aquagraph:
- sites registered once: each intervention type on each road surface, plus observation points;
- per step: one rainfall depth and a capacity per (type, road) site, 0 where nothing is built;
- results: the water depth per observation point and the captured volume.
Today's API stands in with RoadCapture: one capacity per road, capturing only runoff generated on that road's street
cells, so the capacities of all types on a road are summed.
"""

import numpy as np
import pandas as pd

from aquagraph import Aquagraph


def prepare_engine(inputs, roads, points):
    sites = roads[["surface_area", "geometry"]]
    return Aquagraph(inputs, observations=points, runoff_roads=sites, retain_raster=False)


def road_watersheds(engine, road_count):
    """The retained watershed holding most of each road's street cells, 0 where none does."""
    capture = engine.road_capture
    cells = pd.DataFrame({"road": capture.road_indices, "leaf": capture.leaf_ids, "area": capture.areas_m2})
    main_leaf = cells.sort_values("area").groupby("road")["leaf"].last()
    leaf = np.zeros(road_count, int)
    leaf[main_leaf.index.to_numpy()] = main_leaf.to_numpy()
    return leaf


def evaluate(engine, rainfall_mm, capacity_m3):
    """Depth per observation point and captured volume for one storm, given a capacity per (type, road) site."""
    depths = engine.simulate(rainfall_mm, road_capacities_m3=capacity_m3.sum(axis=0))
    return depths, engine.last_captured_volume_m3
