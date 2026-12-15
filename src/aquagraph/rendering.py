"""Materialize depth rasters from immutable water-state snapshots."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .routing import WaterAdditionResult


def leaf_water_levels(state: "WaterAdditionResult") -> NDArray[np.float64]:
    """Resolve each leaf through its active (possibly merged) ancestor."""
    graph = state.capacity_graph
    levels = np.zeros(graph.leaf_count + 1, dtype=np.float64)
    for leaf in range(1, levels.size):
        node_id = leaf
        while not state.nodes[node_id - 1].active:
            node_id = graph.node(node_id).parent_id
            if node_id == 0:
                raise RuntimeError("Leaf has no active capacity pool.")
        level = state.nodes[node_id - 1].water_level_m
        if level is None:
            raise RuntimeError("An active pool must have a water level.")
        levels[leaf] = level
    return levels


def render_depths(state: "WaterAdditionResult") -> NDArray[np.float32]:
    """Render a saved state; graph-only snapshots deliberately have no raster."""
    graph = state.capacity_graph
    if graph.ground_elevation_m is None or graph.leaf_labels is None:
        raise ValueError("Raster rendering requires retain_raster=True at initialization.")
    levels = leaf_water_levels(state)
    ground = graph.ground_elevation_m
    labels = graph.leaf_labels
    retained = labels > 0
    depth = np.zeros(ground.shape, dtype=np.float32)
    with np.errstate(over="raise"):
        depth[retained] = np.maximum(
            levels[labels[retained]] - ground[retained], 0,
        ).astype(np.float32)
    depth[~np.isfinite(ground)] = np.nan
    return depth
