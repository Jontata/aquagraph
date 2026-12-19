"""FlowPaths kept for capture sites: each cell's path, through absorbed basins' spills, ends at its catchment's sink."""

import numpy as np

from aquagraph._kernels.flow_paths import NO_CELL, next_cell
from aquagraph.terrain import build_depression_map, build_depression_map_and_flow_paths
from test_terrain_parity import assert_same, random_case

CASES = 150


def test_paths_stay_in_their_catchment_and_end_at_its_sink():
    rng = np.random.default_rng(7)
    checked = 0
    for case in range(CASES):
        elevation, open_mask, volume = random_case(rng)
        try:
            depressions, flow_paths = build_depression_map_and_flow_paths(
                elevation, minimum_volume_m3=volume, pixel_area_m2=0.16, open_boundary_mask=open_mask,
            )
        except (ValueError, RuntimeError):
            continue
        labels = depressions.catchment_labels.reshape(-1)
        width = depressions.catchment_labels.shape[1]
        directions = flow_paths.flow_directions.reshape(-1)
        for start in np.flatnonzero(labels):
            catchment_id = labels[start]
            sink = depressions.catchments[catchment_id - 1].sink_point
            cell, steps = start, 0
            while (following := next_cell(
                cell, directions, width, flow_paths.basin_sinks, flow_paths.basin_spill_cells,
            )) != NO_CELL:
                cell, steps = following, steps + 1
                assert labels[cell] == catchment_id, f"case {case}: path from {start} leaves catchment {catchment_id}"
                assert steps <= labels.size, f"case {case}: path from {start} cycles"
            assert divmod(cell, width) == sink, f"case {case}: path from {start} ends off the sink"
            checked += 1
    assert checked > 10_000


def test_keeping_flow_paths_leaves_the_depression_map_unchanged():
    rng = np.random.default_rng(8)
    for case in range(40):
        elevation, open_mask, volume = random_case(rng)
        arguments = dict(minimum_volume_m3=volume, pixel_area_m2=0.16, open_boundary_mask=open_mask)
        try:
            expected = build_depression_map(elevation, **arguments)
        except (ValueError, RuntimeError):
            continue
        actual, _ = build_depression_map_and_flow_paths(elevation, **arguments)
        assert_same(expected, actual, f"case {case}", strict=True)
