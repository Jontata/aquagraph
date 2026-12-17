"""Terrain stages against the frozen 2c98c27 implementation (reference_terrain) on random small DEMs.

Heights are coarsely quantized so plateaus, equal saddles and ties are common; cases add NaN, +inf,
-inf or masked holes, open-boundary rows, and float32 or float64 input. Intermediate stage outputs
must match by value (integer arrays and float grids may narrow, e.g. int32 labels or float32 heights);
build_depression_map must match exactly, dtypes and scalar types included. Failures must match by
error type and message.
"""

from dataclasses import fields, is_dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from aquagraph.terrain import build_depression_map
from aquagraph.terrain.capacity import build_capacity_graph
from aquagraph.terrain.catchments import _map_downhill
from aquagraph.terrain.hierarchy import (
    build_depression_hierarchy,
    find_spill_edges,
    map_volume_depressions,
)
from reference_terrain import capacity as reference_capacity
from reference_terrain import catchments as reference_catchments
from reference_terrain import depressions as reference_depressions
from reference_terrain import hierarchy as reference_hierarchy

CASES = 300
SEED = 20261217
PIXEL_AREA_M2 = 0.16
INTERMEDIATE_STAGES = ("downhill", "hierarchy", "mapping", "spill_edges", "capacity")

REFERENCE = SimpleNamespace(
    map_downhill=reference_catchments._map_downhill,
    build_hierarchy=reference_hierarchy.build_depression_hierarchy,
    map_volume=reference_hierarchy.map_volume_depressions,
    spill_edges=reference_hierarchy.find_spill_edges,
    compact=reference_depressions._compact_labels,
    capacity=reference_capacity.build_capacity_graph,
    build_map=reference_depressions.build_depression_map,
)
CURRENT = SimpleNamespace(
    map_downhill=_map_downhill,
    build_hierarchy=build_depression_hierarchy,
    map_volume=map_volume_depressions,
    spill_edges=find_spill_edges,
    compact=lambda labels: labels,  # the mapping's labels are already uint16/uint32
    capacity=build_capacity_graph,
    build_map=build_depression_map,
)


def random_case(rng: np.random.Generator):
    rows, cols = (int(n) for n in rng.integers(1, 40, size=2))
    levels = int(rng.choice([2, 4, 8, 50, 1000]))
    elevation = rng.integers(0, levels, size=(rows, cols)) * float(rng.choice([0.1, 0.25, 1.0]))
    if rng.random() < 0.5:
        elevation += rng.normal(0, 0.05, size=elevation.shape).round(2)
    hole_kind = str(rng.choice(["none", "nan", "inf", "-inf", "mask"]))
    holes = rng.random(elevation.shape) < rng.choice([0.02, 0.1])
    if hole_kind == "mask":
        elevation = np.ma.array(elevation, mask=holes)
    elif hole_kind != "none":
        elevation[holes] = float(hole_kind)
    if rng.random() < 0.5:
        elevation = elevation.astype(np.float32)
    open_mask = None
    if rng.random() < 0.2:
        open_mask = np.zeros(elevation.shape, dtype=bool)
        open_mask[rng.integers(0, rows), :] = True
    volume = float(rng.choice([0.01, 0.1, 1.0, 5.0]))
    return elevation, open_mask, volume


def attempt(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except (ValueError, RuntimeError) as error:
        return f"{type(error).__name__}: {error}"


def run_stages(stages: SimpleNamespace, elevation, open_mask, volume) -> dict:
    results = {
        "downhill": attempt(stages.map_downhill, elevation, open_mask),
        "map": attempt(
            stages.build_map, elevation, minimum_volume_m3=volume,
            pixel_area_m2=PIXEL_AREA_M2, open_boundary_mask=open_mask,
        ),
    }
    hierarchy = results["hierarchy"] = attempt(
        stages.build_hierarchy, elevation, open_boundary_mask=open_mask,
    )
    if isinstance(hierarchy, str):
        return results
    mapping = results["mapping"] = attempt(
        stages.map_volume, hierarchy, minimum_volume_m3=volume, pixel_area_m2=PIXEL_AREA_M2,
    )
    if isinstance(mapping, str):
        return results
    results["spill_edges"] = attempt(stages.spill_edges, hierarchy, mapping)
    results["capacity"] = attempt(
        stages.capacity, hierarchy.elevation, stages.compact(mapping.catchment_labels),
        pixel_area_m2=PIXEL_AREA_M2,
    )
    return results


def _is_nan(value) -> bool:
    return isinstance(value, (float, np.floating)) and value != value


def assert_same(expected, actual, where: str, *, strict: bool) -> None:
    """Equal values, failure messages included.

    strict also requires equal dtypes, dataclass fields and scalar types; otherwise integer arrays
    and float grids may use a narrower dtype of the same kind, and a signed integer grid may be
    stored unsigned (its values are compared as they are).
    """
    if isinstance(expected, str) or isinstance(actual, str):
        assert actual == expected, f"{where}: {actual!r} != {expected!r}"
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray) and actual.shape == expected.shape, where
        if actual.dtype != expected.dtype:
            narrower = actual.dtype.kind == expected.dtype.kind and actual.itemsize < expected.itemsize
            unsigned = actual.dtype.kind == "u" and expected.dtype.kind == "i" and actual.ndim == 2
            assert not strict and (
                narrower and (actual.dtype.kind == "i" or actual.ndim == 2) or unsigned
            ), f"{where}: dtype {actual.dtype} != {expected.dtype}"
            if narrower:
                expected = expected.astype(actual.dtype)
        np.testing.assert_array_equal(actual, expected, err_msg=where)
    elif is_dataclass(expected):
        if strict:
            assert [f.name for f in fields(actual)] == [f.name for f in fields(expected)], where
        for item in fields(expected):
            name = item.name
            assert_same(getattr(expected, name), getattr(actual, name), f"{where}.{name}", strict=strict)
    elif isinstance(expected, (tuple, list, dict)):
        assert not strict or type(actual) is type(expected), where
        assert len(actual) == len(expected), f"{where}: length {len(actual)} != {len(expected)}"
        keys = expected.keys() if isinstance(expected, dict) else range(len(expected))
        for key in keys:
            assert_same(expected[key], actual[key], f"{where}[{key!r}]", strict=strict)
    else:
        assert not strict or type(actual) is type(expected), f"{where}: {type(actual).__name__}"
        both_nan = _is_nan(expected) and _is_nan(actual)
        assert actual == expected or both_nan, f"{where}: {actual!r} != {expected!r}"


@pytest.fixture(scope="module")
def stage_results() -> list[tuple[int, dict, dict]]:
    rng = np.random.default_rng(SEED)
    results = []
    for index in range(CASES):
        elevation, open_mask, volume = random_case(rng)
        results.append((
            index,
            run_stages(REFERENCE, elevation, open_mask, volume),
            run_stages(CURRENT, elevation, open_mask, volume),
        ))
    return results


@pytest.mark.parametrize("stage", INTERMEDIATE_STAGES)
def test_stage_matches_reference_values(stage_results, stage: str) -> None:
    for index, expected, actual in stage_results:
        if stage in expected:
            assert stage in actual, f"case {index}: {stage} did not run"
            assert_same(expected[stage], actual[stage], f"case {index} {stage}", strict=False)


def test_depression_map_is_identical_to_reference(stage_results) -> None:
    errors = 0
    for index, expected, actual in stage_results:
        if isinstance(expected["map"], str) or isinstance(actual["map"], str):
            assert actual["map"] == expected["map"], f"case {index}"
            errors += 1
        else:
            assert_same(expected["map"], actual["map"], f"case {index}", strict=True)
    assert errors < len(stage_results) // 4, "Too few cases prepare successfully to be informative."
