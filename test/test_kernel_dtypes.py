"""Terrain stages with the wide dtypes of large grids (int64 indices, uint32 labels) against the reference."""

from types import SimpleNamespace

import numpy as np

from aquagraph.terrain import catchments, hierarchy
from test_terrain_parity import CURRENT, INTERMEDIATE_STAGES, REFERENCE, assert_same, random_case, run_stages

CASES = 80


def with_uint32_labels(stages: SimpleNamespace) -> SimpleNamespace:
    compact = stages.compact
    return SimpleNamespace(**{**vars(stages), "compact": lambda labels: compact(labels).astype(np.uint32)})


def test_int64_indices_and_uint32_labels_match_reference(monkeypatch) -> None:
    for module in (catchments, hierarchy):
        monkeypatch.setattr(module, "index_dtype", lambda cell_count: np.int64)
    reference, current = with_uint32_labels(REFERENCE), with_uint32_labels(CURRENT)
    rng = np.random.default_rng(5)
    for case in range(CASES):
        arguments = random_case(rng)
        expected, actual = run_stages(reference, *arguments), run_stages(current, *arguments)
        for stage in (*INTERMEDIATE_STAGES, "map"):
            if stage in expected:
                strict = stage in ("capacity", "map")
                assert_same(expected[stage], actual[stage], f"case {case} {stage}", strict=strict)
        if not isinstance(actual["downhill"], str):
            assert actual["downhill"].basin_labels.dtype == np.int64
