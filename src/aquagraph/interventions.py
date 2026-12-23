"""Point-registered hidden storage and directed, event-volume pond transfers."""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
from numpy.typing import ArrayLike, NDArray
from shapely.geometry import Point

from .observations import geometries_in_grid, point_data


class InterventionConfigError(ValueError):
    """An intervention cannot be registered on the prepared landscape."""


def volume_vector(values: ArrayLike | None, count: int, name: str) -> NDArray[np.float64]:
    result = np.zeros(count) if values is None else np.array(values, dtype=np.float64, copy=True)
    if result.shape != (count,) or not np.isfinite(result).all() or (result < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative, {count} values.")
    if not np.isfinite(result.sum()):
        raise ValueError(f"{name} total must remain finite.")
    return result


@dataclass(frozen=True)
class PondInterventions:
    leaf_count: int
    storage_leaves: NDArray[np.int64]
    transfer_offsets: NDArray[np.int64]
    transfer_targets: NDArray[np.int64]
    transfer_order: NDArray[np.int64]

    @classmethod
    def empty(cls, leaf_count: int) -> "PondInterventions":
        return cls(leaf_count, *(np.empty(0, np.int64) for _ in range(4)))

    @classmethod
    def compile(cls, storage_sites, transfer_sites, prepared) -> "PondInterventions":
        """Storage sites are Points; transfers are two-vertex source/destination LineStrings.

        Sources must drain to retained depressions. A destination on valid
        outlet-draining ground (leaf 0) sends its water outside the model.
        Connections are assumed cycle-free, including natural return paths.
        """
        leaf_count = prepared.depression_map.capacity_graph.leaf_count
        storage = sources = targets = np.empty(0, np.int64)
        try:
            if storage_sites is not None:
                storage, _ = point_data(storage_sites, prepared, "Storage sites")
                cls._require_ponds(storage, "storage_sites")
            if transfer_sites is not None:
                lines = geometries_in_grid(transfer_sites, prepared.crs)
                if (
                    not lines.geom_type.eq("LineString").all()
                    or any(len(line.coords) != 2 for line in lines.geometry)
                ):
                    raise ValueError("transfer_sites require two-vertex LineStrings.")
                starts = gpd.GeoDataFrame(
                    geometry=[Point(line.coords[0]) for line in lines.geometry], crs=prepared.crs,
                )
                ends = gpd.GeoDataFrame(
                    geometry=[Point(line.coords[1]) for line in lines.geometry], crs=prepared.crs,
                )
                sources, _ = point_data(starts, prepared, "Transfer sources")
                targets, _ = point_data(ends, prepared, "Transfer destinations")
                cls._require_ponds(sources, "transfer_sites source")
        except ValueError as error:
            raise InterventionConfigError(f"Invalid pond intervention configuration: {error}") from error
        order = np.lexsort((np.arange(sources.size), targets, sources)).astype(np.int64)
        offsets = (
            np.searchsorted(sources[order], np.arange(leaf_count + 2)).astype(np.int64)
            if sources.size else np.empty(0, np.int64)
        )
        return cls(
            leaf_count, storage.astype(np.int64), offsets, targets[order].astype(np.int64), order,
        )

    @staticmethod
    def _require_ponds(leaves, name):
        if (leaves == 0).any():
            index = int(np.flatnonzero(leaves == 0)[0])
            raise ValueError(f"{name}[{index}] does not map to a retained depression.")

    def capacities(self, storage_m3=None, transfer_m3=None):
        storage = volume_vector(storage_m3, self.storage_leaves.size, "storage_m3")
        per_leaf = np.zeros(self.leaf_count + 1) if storage.size else np.empty(0)
        if storage.size:
            np.add.at(per_leaf, self.storage_leaves, storage)
        transfers = volume_vector(transfer_m3, self.transfer_order.size, "transfer_m3")
        return per_leaf, transfers[self.transfer_order]
