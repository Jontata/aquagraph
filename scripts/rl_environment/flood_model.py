"""The only module that calls Aquagraph: preparing or loading the engine and evaluating one storm for a layout.

What the environment needs from Aquagraph:
- sites registered once: every road surface, plus observation points;
- per step: one rainfall depth and a capacity per (type, road), 0 where nothing is built;
- results: the water depth per observation point and the captured volume.
Each type's intake decides where its capacity goes: flow-through types keep the water crossing the road (its own
runoff, runoff from upstream, spill from upstream ponds), footprint types only the runoff generated on it.
"""

import dataclasses
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from aquagraph import Aquagraph
from interventions import INTERVENTIONS

RUNOFF_FUNCTIONS = Path(__file__).with_name("daily_rain_runoff.yaml")  # storms.py draws daily rain


def prepare_engine(inputs, roads, points):
    sites = roads[["surface_area", "geometry"]]
    return Aquagraph(
        inputs, runoff_functions=RUNOFF_FUNCTIONS, observations=points, capture_sites=sites, retain_raster=False,
    )


def engine_manifest(inputs, roads, points):
    """The DEM file's name, size and time, and an ordered digest of the runoff settings and every layer, site and point."""
    terrain = inputs.terrain.stat()
    layers = {field.name: getattr(inputs, field.name) for field in dataclasses.fields(inputs)}
    frames = {
        **{name: layer for name, layer in layers.items() if isinstance(layer, gpd.GeoDataFrame)},
        "sites": roads[["surface_area", "geometry"]], "points": points,
    }
    return {
        "dem": {"name": inputs.terrain.name, "bytes": terrain.st_size, "mtime_ns": terrain.st_mtime_ns},
        "runoff": hashlib.sha256(RUNOFF_FUNCTIONS.read_text().encode()).hexdigest(),
        **{name: _digest(frame) for name, frame in frames.items()},
    }


def save_engine(engine, path, manifest):
    engine.save(path)
    _manifest_path(path).write_text(json.dumps(manifest, indent=2))


def load_engine(path, manifest):
    manifest_path = _manifest_path(path)
    if not manifest_path.exists():
        raise ValueError(f"{path} has no manifest {manifest_path.name}; build it again with --save-engine.")
    saved = json.loads(manifest_path.read_text())
    changed = sorted(key for key in manifest.keys() | saved.keys() if manifest.get(key) != saved.get(key))
    if changed:
        raise ValueError(f"{path} was built from other inputs ({', '.join(changed)}); save a new engine.")
    return Aquagraph.load(path)


def _manifest_path(path):
    path = Path(path)
    return path.with_name(path.name + ".json")


def _digest(frame):
    digest = hashlib.sha256(frame.drop(columns=frame.geometry.name).to_csv().encode())
    digest.update(b"".join(shapely.to_wkb(frame.geometry.to_numpy())))
    return digest.hexdigest()


def road_catchments(engine, road_count):
    """The retained catchment holding most of each road's cells, 0 where none does."""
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
