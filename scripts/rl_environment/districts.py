"""Action units: districts, groups of watersheds that drain together, sized by catchment area."""

import numpy as np


def districts_of_leaves(graph, min_area_m2):
    """District per leaf: watersheds gathered downstream until their catchment reaches min_area_m2.

    Downstream of a node is its merge-tree parent, or for a root the leaf its overflow spills into (0: outside).
    """
    downstream = np.array([node.parent_id or node.spill_target_leaf_id for node in graph.nodes])
    pending_upstream = np.bincount(downstream, minlength=len(graph.nodes) + 1)[1:]
    leaves = [[node.node_id] if node.children is None else [] for node in graph.nodes]
    area = np.array([node.surface_areas.total_area_m2 if node.children is None else 0.0 for node in graph.nodes])
    district = np.full(graph.leaf_count + 1, -1)
    count = 0
    ready = list(np.flatnonzero(pending_upstream == 0))
    while ready:
        index = ready.pop()
        target = downstream[index] - 1
        if leaves[index] and (area[index] >= min_area_m2 or target < 0):
            district[leaves[index]] = count
            count += 1
            leaves[index], area[index] = [], 0.0
        if target >= 0:
            leaves[target] += leaves[index]
            area[target] += area[index]
            pending_upstream[target] -= 1
            if pending_upstream[target] == 0:
                ready.append(target)
    return district


def district_of_roads(graph, road_leaf, min_area_m2):
    """Each road's district, numbered over the districts that hold roads; -1 for roads in no watershed."""
    district = np.where(road_leaf > 0, districts_of_leaves(graph, min_area_m2)[road_leaf], -1)
    actionable = np.unique(district[district >= 0])
    return np.where(district >= 0, np.searchsorted(actionable, district), -1), len(actionable)
