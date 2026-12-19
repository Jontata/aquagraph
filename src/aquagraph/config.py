"""Load and validate bundled or caller-supplied runoff settings from YAML."""

from pathlib import Path

import yaml

from .runoff import CurveNumberRunoff, _abstraction_ratio, _curve_number

DEFAULT_CONFIG_PATH = Path(__file__).with_name("defaults.yaml")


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
        if surface_class not in (
            "house", "sewered_house", "street", "sewered_street", "paved", "sewered_paved", "unknown", "soil",
        ):
            raise ValueError(f"{ratio_key} has an unknown runoff class {surface_class!r}.")
        ratios[surface_class] = _abstraction_ratio(value, f"{ratio_key}.{surface_class}")
    numbers = _mapping(runoff.get("curve_numbers"), "runoff.curve_numbers")
    soil_table = _mapping(numbers.get("soil_by_class"), "runoff.curve_numbers.soil_by_class")
    soil_numbers = {}
    for soil_class, value in soil_table.items():
        if not isinstance(soil_class, str):
            raise ValueError(f"Soil class {soil_class!r} must be a string label.")
        soil_numbers[soil_class] = _curve_number(value, f"Soil class {soil_class} curve number")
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
        paved_curve_number=_curve_number(numbers.get("paved", numbers.get("street")), "Paved curve number"),
        sewered_paved_curve_number=_curve_number(
            numbers.get("sewered_paved", numbers.get("sewered_street")), "Sewered paved curve number",
        ),
        initial_abstraction_ratio_by_class=ratios,
    )
