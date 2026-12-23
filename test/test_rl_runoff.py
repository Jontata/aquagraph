import sys
from dataclasses import replace
from pathlib import Path

from aquagraph.config import load_runoff_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rl_environment"))
from flood_model import RUNOFF_FUNCTIONS  # noqa: E402

SEWERED = ("sewered_house", "sewered_street", "sewered_paved")


def test_daily_rain_runoff_only_changes_the_sewered_abstraction():
    assert load_runoff_model(RUNOFF_FUNCTIONS) == replace(
        load_runoff_model(), initial_abstraction_ratio_by_class=dict.fromkeys(SEWERED, 1.0),
    )


def test_sewered_surfaces_produce_runoff_only_above_45_mm():
    model = load_runoff_model(RUNOFF_FUNCTIONS)
    assert not any(model.class_depths_mm(44, ())[2::2])
    assert all(model.class_depths_mm(48, ())[2::2])
