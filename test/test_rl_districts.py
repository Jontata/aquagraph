"""Districts of scripts/rl_environment: catchments gathered downstream until they reach the minimum area."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rl_environment"))

from districts import districts_of_leaves  # noqa: E402


def node(node_id, parent_id=0, children=None, spill_target=0, area=0.0):
    return SimpleNamespace(
        node_id=node_id, parent_id=parent_id, children=children, spill_target_leaf_id=spill_target,
        surface_areas=SimpleNamespace(total_area_m2=area),
    )


def test_catchments_gather_through_merges_and_spills_until_the_minimum_area():
    # Leaves 1 and 2 merge into root 4, which spills into leaf 3; leaf 3 drains outside.
    graph = SimpleNamespace(leaf_count=3, nodes=[
        node(1, parent_id=4, area=4), node(2, parent_id=4, area=4), node(3, area=10),
        node(4, children=(1, 2), spill_target=3),
    ])
    np.testing.assert_array_equal(districts_of_leaves(graph, 5)[1:], [0, 0, 1])
    np.testing.assert_array_equal(districts_of_leaves(graph, 10)[1:], [0, 0, 0])
