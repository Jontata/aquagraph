"""In-memory elevation-based depression analysis."""

from .build_depression_map import DepressionMap, Watershed, build_depression_map
from .capacity_graph import CapacityGraph, CapacityNode, SpillConnection, StorageCurve, SurfaceAreas
from .water_simulation import NodeWaterState, WaterAdditionResult, WaterSimulation

__all__ = [
    "DepressionMap", "Watershed", "build_depression_map",
    "CapacityGraph", "CapacityNode", "SpillConnection", "StorageCurve",
    "SurfaceAreas",
    "NodeWaterState", "WaterAdditionResult", "WaterSimulation",
]
