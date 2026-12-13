"""In-memory elevation-based depression analysis."""

from .build_depression_map import DepressionMap, Watershed, build_depression_map

__all__ = ["DepressionMap", "Watershed", "build_depression_map"]
