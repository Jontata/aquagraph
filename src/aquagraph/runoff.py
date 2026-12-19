"""Event-based SCS curve-number runoff from exclusive catchment surface areas."""

import math
from dataclasses import dataclass, field
from numbers import Real
from .terrain.capacity import CapacityGraph


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _curve_number(value: object, name: str) -> float:
    number = _number(value, name)
    if not 0 < number <= 100:
        raise ValueError(f"{name} must be greater than 0 and at most 100.")
    return number


def _abstraction_ratio(value: object, name: str) -> float:
    ratio = _number(value, name)
    if not 0 <= ratio <= 1:
        raise ValueError(f"{name} must be between 0 and 1.")
    return ratio


def curve_number_runoff_mm(
    rainfall_mm: float,
    curve_number: float,
    *,
    initial_abstraction_ratio: float = 0.2,
) -> float:
    """Direct runoff in mm from one complete event, not an infiltration rate."""
    rainfall = _number(rainfall_mm, "rainfall_mm")
    if rainfall < 0:
        raise ValueError("rainfall_mm must be nonnegative.")
    cn = _curve_number(curve_number, "curve_number")
    ratio = _abstraction_ratio(initial_abstraction_ratio, "initial_abstraction_ratio")
    retention = 25400 / cn - 254
    if not math.isfinite(retention):
        raise ValueError("curve_number produces nonfinite potential retention.")
    abstraction = ratio * retention
    if rainfall <= abstraction:
        return 0.0
    excess = rainfall - abstraction
    # Equivalent to excess**2 / (excess + retention), without squaring overflow.
    return excess / (1 + retention / excess)


@dataclass(frozen=True)
class CurveNumberRunoff:
    house_curve_number: float
    street_curve_number: float
    unknown_curve_number: float
    soil_curve_numbers: dict[str, float]
    initial_abstraction_ratio: float
    sewered_house_curve_number: float
    sewered_street_curve_number: float
    paved_curve_number: float
    sewered_paved_curve_number: float
    initial_abstraction_ratio_by_class: dict[str, float] = field(default_factory=dict)

    def initial_abstraction_ratio_for(self, surface_class: str) -> float:
        return self.initial_abstraction_ratio_by_class.get(
            surface_class, self.initial_abstraction_ratio,
        )

    def class_depths_mm(self, rainfall_mm: float, soil_classes: tuple[str, ...]) -> list[float]:
        """Runoff depth of unknown, house, sewered_house, street, sewered_street, paved, sewered_paved, then
        each soil class."""
        named = (
            ("unknown", self.unknown_curve_number), ("house", self.house_curve_number),
            ("sewered_house", self.sewered_house_curve_number), ("street", self.street_curve_number),
            ("sewered_street", self.sewered_street_curve_number), ("paved", self.paved_curve_number),
            ("sewered_paved", self.sewered_paved_curve_number),
        )
        soil_ratio = self.initial_abstraction_ratio_for("soil")
        return [
            *(
                curve_number_runoff_mm(
                    rainfall_mm, cn, initial_abstraction_ratio=self.initial_abstraction_ratio_for(name),
                )
                for name, cn in named
            ),
            *(
                curve_number_runoff_mm(
                    rainfall_mm, self.soil_curve_numbers[label], initial_abstraction_ratio=soil_ratio,
                )
                for label in soil_classes
            ),
        ]

    def leaf_volumes_m3(self, graph: CapacityGraph, rainfall_mm: float) -> dict[int, float]:
        """Partition leaf areas before runoff; sewer effects use effective CNs."""
        rainfall = _number(rainfall_mm, "rainfall_mm")
        if rainfall < 0:
            raise ValueError("rainfall_mm must be nonnegative.")
        surface_depths = [
            curve_number_runoff_mm(
                rainfall, cn,
                initial_abstraction_ratio=self.initial_abstraction_ratio_for(surface_class),
            )
            for surface_class, cn in (
                ("house", self.house_curve_number),
                ("sewered_house", self.sewered_house_curve_number),
                ("street", self.street_curve_number),
                ("sewered_street", self.sewered_street_curve_number),
                ("unknown", self.unknown_curve_number),
                ("paved", self.paved_curve_number),
                ("sewered_paved", self.sewered_paved_curve_number),
            )
        ]
        soil_ratio = self.initial_abstraction_ratio_for("soil")
        soil_depths = {
            group: curve_number_runoff_mm(rainfall, cn, initial_abstraction_ratio=soil_ratio)
            for group, cn in self.soil_curve_numbers.items()
        }
        volumes = {}
        for node in graph.nodes[:graph.leaf_count]:
            areas = node.surface_areas
            if areas is None:
                raise ValueError(f"Leaf {node.node_id} has no surface-area classification.")
            missing = set(areas.soil_areas_m2) - soil_depths.keys()
            if missing:
                raise ValueError(
                    f"Leaf {node.node_id} has no configured runoff parameters for soil classes "
                    f"{sorted(missing)}."
                )
            contributions = [(areas.unknown_area_m2, surface_depths[4])]
            for name, total_area, sewered_area, depths in (
                ("house", areas.house_area_m2, areas.sewered_house_area_m2, surface_depths[:2]),
                ("street", areas.street_area_m2, areas.sewered_street_area_m2, surface_depths[2:4]),
                ("paved", areas.paved_area_m2, areas.sewered_paved_area_m2, surface_depths[5:7]),
            ):
                total = _number(total_area, f"Leaf {node.node_id} {name} area")
                sewered = _number(sewered_area, f"Leaf {node.node_id} sewered {name} area")
                if total < 0:
                    raise ValueError(f"Leaf {node.node_id} surface areas must be nonnegative.")
                if not 0 <= sewered <= total:
                    raise ValueError(
                        f"Leaf {node.node_id} sewered {name} area must be between 0 and its total."
                    )
                contributions.extend(((total - sewered, depths[0]), (sewered, depths[1])))
            contributions.extend(
                (area, soil_depths[group]) for group, area in areas.soil_areas_m2.items()
            )
            amounts = []
            for area, depth in contributions:
                area = _number(area, f"Leaf {node.node_id} surface area")
                if area < 0:
                    raise ValueError(f"Leaf {node.node_id} surface areas must be nonnegative.")
                amounts.append(area * (depth / 1000))
            volume = math.fsum(amounts)
            if not math.isfinite(volume):
                raise ValueError(f"Leaf {node.node_id} runoff volume must remain finite.")
            volumes[node.node_id] = volume
        return volumes
