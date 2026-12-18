"""Drainage kept for capture sites: each cell's path, through absorbed basins' spills, ends at its watershed's bottom."""

import numpy as np

from aquagraph._kernels.drainage import NO_CELL, next_cell
from aquagraph.terrain import build_depression_map, build_depression_map_and_drainage
from test_terrain_parity import assert_same, random_case

CASES = 150


def test_paths_stay_in_their_watershed_and_end_at_its_bottom():
    rng = np.random.default_rng(7)
    checked = 0
    for case in range(CASES):
        elevation, open_mask, volume = random_case(rng)
        try:
            depressions, drainage = build_depression_map_and_drainage(
                elevation, minimum_volume_m3=volume, pixel_area_m2=0.16, open_boundary_mask=open_mask,
            )
        except (ValueError, RuntimeError):
            continue
        labels = depressions.catchment_labels.reshape(-1)
        width = depressions.catchment_labels.shape[1]
        directions = drainage.flow_directions.reshape(-1)
        for start in np.flatnonzero(labels):
            group = labels[start]
            bottom = depressions.watersheds[group - 1].bottom_point
            cell, steps = start, 0
            while (following := next_cell(
                cell, directions, width, drainage.basin_sinks, drainage.basin_spill_cells,
            )) != NO_CELL:
                cell, steps = following, steps + 1
                assert labels[cell] == group, f"case {case}: path from {start} leaves watershed {group}"
                assert steps <= labels.size, f"case {case}: path from {start} cycles"
            assert divmod(cell, width) == bottom, f"case {case}: path from {start} ends off the bottom"
            checked += 1
    assert checked > 10_000


def test_keeping_drainage_leaves_the_depression_map_unchanged():
    rng = np.random.default_rng(8)
    for case in range(40):
        elevation, open_mask, volume = random_case(rng)
        arguments = dict(minimum_volume_m3=volume, pixel_area_m2=0.16, open_boundary_mask=open_mask)
        try:
            expected = build_depression_map(elevation, **arguments)
        except (ValueError, RuntimeError):
            continue
        actual, _ = build_depression_map_and_drainage(elevation, **arguments)
        assert_same(expected, actual, f"case {case}", strict=True)
