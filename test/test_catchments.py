"""Downhill flow directions: ties, sinks, plateaus, NoData and open boundaries."""

import numpy as np

from aquagraph.terrain.catchments import _map_downhill

OUT = -1


def _strictly_rising_heights(rows: int, cols: int) -> np.ndarray:
    return 10.0 + np.arange(rows * cols, dtype=float).reshape(rows, cols) / 100


def test_pits_ties_and_boundary() -> None:
    elevation = _strictly_rising_heights(5, 5)
    elevation[2, 1:4] = [2, 5, 2]

    flow_to = _map_downhill(elevation).flow_to
    assert flow_to[2, 1] == 11 and flow_to[2, 3] == 13
    assert flow_to[2, 2] == 11
    assert (flow_to[[0, -1], :] == OUT).all() and (flow_to[:, [0, -1]] == OUT).all()

    open_boundary_mask = np.zeros((5, 5), dtype=bool)
    open_boundary_mask[2, 3] = True
    flow_to = _map_downhill(elevation, open_boundary_mask).flow_to
    assert flow_to[2, 3] == OUT and flow_to[2, 1] == 11


def test_plateau_drains_through_its_lowest_exit_and_nodata_is_a_barrier() -> None:
    elevation = _strictly_rising_heights(5, 6)
    elevation[2, 1:5] = [4, 4, 1, np.nan]

    flow_to = _map_downhill(elevation).flow_to
    assert flow_to[2, 1] == 14 and flow_to[2, 2] == 15 and flow_to[2, 3] == 15
    assert flow_to[2, 4] == OUT
    assert flow_to[3, 1] == 13
    assert flow_to[1, 4] == 15
