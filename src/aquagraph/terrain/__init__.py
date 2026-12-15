"""Static catchments, depressions and pool capacities."""

from .capacity import CapacityGraph, CapacityNode, SpillConnection, StorageCurve, SurfaceAreas
from .depressions import DepressionMap, Watershed, build_depression_map

__all__ = [
    "DepressionMap", "Watershed", "build_depression_map",
    "CapacityGraph", "CapacityNode", "SpillConnection", "StorageCurve", "SurfaceAreas",
]
