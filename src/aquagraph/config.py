"""Load and validate bundled defaults or caller-supplied YAML settings."""

from pathlib import Path

import numpy as np
import yaml

from .runoff import CurveNumberRunoff, _abstraction_ratio, _curve_number

DEFAULT_CONFIG_PATH = Path(__file__).with_name("defaults.yaml")


def load_road_widths(config_path: str | Path | None = None) -> dict[str, float]:
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("road_widths_m"), dict):
        raise ValueError("Surface config must contain a road_widths_m mapping.")
    widths = {}
    for category, value in config["road_widths_m"].items():
        if category == "Fiktiv" or value is None:
            continue
        if (
            not isinstance(category, str) or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value) or value <= 0
        ):
            raise ValueError(f"Road width for {category!r} must be finite and positive.")
        widths[category] = float(value)
    return widths


def _mapping(value: object, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping.")
    return value


def load_runoff_model(config_path: str | Path | None = None) -> CurveNumberRunoff:
    """Load a runoff section once; custom YAML follows the bundled config schema."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    config = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "Runoff config")
    runoff = _mapping(config.get("runoff"), "runoff")
    if runoff.get("method") != "scs_curve_number":
        raise ValueError("Only the scs_curve_number runoff method is supported.")
    if runoff.get("rainfall_depth_unit") != "mm" or runoff.get("runoff_depth_unit") != "mm":
        raise ValueError("Runoff rainfall and depth units must both be mm.")
    if runoff.get("antecedent_moisture_condition") != "II":
        raise ValueError("Only antecedent moisture condition II is supported.")
    ratio = _abstraction_ratio(runoff.get("initial_abstraction_ratio"), "initial_abstraction_ratio")
    ratio_key = "initial_abstraction_ratio_by_class"
    ratios = {}
    for surface_class, value in _mapping(runoff.get(ratio_key, {}), ratio_key).items():
        if surface_class not in ("house", "sewered_house", "street", "sewered_street", "unknown", "soil"):
            raise ValueError(f"{ratio_key} has an unknown runoff class {surface_class!r}.")
        ratios[surface_class] = _abstraction_ratio(value, f"{ratio_key}.{surface_class}")
    numbers = _mapping(runoff.get("curve_numbers"), "runoff.curve_numbers")
    soil_table = _mapping(
        numbers.get("soil_fair_grass_by_hsg"), "runoff.curve_numbers.soil_fair_grass_by_hsg",
    )
    group_numbers = {
        group: _curve_number(soil_table.get(group), f"Soil group {group} curve number")
        for group in ("A", "B", "C", "D")
    }
    soil_groups = _mapping(runoff.get("soil_hsg_by_jb"), "runoff.soil_hsg_by_jb")
    soil_numbers = {}
    for jb, group in soil_groups.items():
        if isinstance(jb, bool) or not isinstance(jb, int) or jb < 1:
            raise ValueError("Soil runoff keys must be positive integer JB codes.")
        if not isinstance(group, str) or group not in group_numbers:
            raise ValueError(f"JB {jb} must reference soil group A, B, C or D.")
        soil_numbers[jb] = group_numbers[group]
    return CurveNumberRunoff(
        house_curve_number=_curve_number(numbers.get("house"), "House curve number"),
        street_curve_number=_curve_number(numbers.get("street"), "Street curve number"),
        unknown_curve_number=_curve_number(numbers.get("unknown"), "Unknown-ground curve number"),
        soil_curve_numbers=soil_numbers,
        initial_abstraction_ratio=ratio,
        sewered_house_curve_number=_curve_number(
            numbers.get("sewered_house"), "Sewered house curve number",
        ),
        sewered_street_curve_number=_curve_number(
            numbers.get("sewered_street"), "Sewered street curve number",
        ),
        initial_abstraction_ratio_by_class=ratios,
    )
