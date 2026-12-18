"""Static catchments, depressions and pool capacities."""

from .capacity import CapacityGraph, CapacityNode, SpillConnection, StorageCurve, SurfaceAreas
from .depressions import DepressionMap, Drainage, Watershed, build_depression_map, build_depression_map_and_drainage

__all__ = [
    "DepressionMap", "Drainage", "Watershed", "build_depression_map", "build_depression_map_and_drainage",
    "CapacityGraph", "CapacityNode", "SpillConnection", "StorageCurve", "SurfaceAreas",
]
