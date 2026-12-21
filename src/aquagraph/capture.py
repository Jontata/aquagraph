"""Capture sites: footprints where capture elements sit, compiled once against the prepared graph.

A site's cells are the non-roof cells of retained catchments whose centres its polygon covers; where sites overlap,
the first site owns the cell. A site has one element per catchment (leaf) it covers, holding the share
area / max(nominal area, mapped area) of each of the site's two capacities:

- flow-through: the element keeps the water crossing its cells (rain on them, runoff from cells upstream, spill
  entering its leaf upstream of it, and the runoff passed on by elements upstream) up to its capacity, and passes the rest
  to its destination, the element after its outlet or the leaf's pond;
- footprint: a capacity depth over its own cells that keeps runoff generated on them before it flows on.

Paths follow the flow directions and continue through small depressions over the saddle where preparation
absorbed them, so a site sees its whole upstream area, not only the cells down to the nearest sink.
"""

import logging
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from rasterio.features import geometry_mask
from rasterio.windows import Window, transform as window_transform

from ._kernels.flow_paths import compile_sites
from ._kernels.surfaces import label_class_counts
from .observations import geometries_in_grid
from .preparation.surfaces import (
    HOUSE, NODATA, PAVED, SEWERED_HOUSE, SEWERED_PAVED, SEWERED_STREET, SOIL_OFFSET, STREET, UNKNOWN,
)
from .routing import CaptureElements

logger = logging.getLogger(__name__)

CLASS_CODES = (  # CurveNumberRunoff.class_depths_mm order
    UNKNOWN, HOUSE, SEWERED_HOUSE, STREET, SEWERED_STREET, PAVED, SEWERED_PAVED,
)
ROOF_CODES = (HOUSE, SEWERED_HOUSE)
CODE_COUNT = SEWERED_PAVED + 1


@dataclass(frozen=True)
class CaptureSites:
    """Elements of the sites, ordered by leaf, then site; areas per class follow CLASS_CODES, then soil classes.

    local_areas_m2 are the cells whose water first reaches a site cell in the element (its own cells included),
    footprint_areas_m2 its own cells, direct_areas_m2 per leaf ID the cells that reach their pond past no site.
    """

    site_count: int
    soil_classes: tuple[str, ...]
    elements: CaptureElements
    element_sites: NDArray[np.int64]
    element_areas_m2: NDArray[np.float64]
    capacity_weights: NDArray[np.float64]
    local_areas_m2: NDArray[np.float64]
    footprint_areas_m2: NDArray[np.float64]
    footprint_weights: NDArray[np.float64]
    direct_areas_m2: NDArray[np.float64]

    @classmethod
    def compile(cls, sites, prepared, soil_classes: tuple[str, ...] = ()) -> "CaptureSites":
        """Sites are polygons in stable row order, with an optional nominal surface_area in m2."""
        sites = geometries_in_grid(sites, prepared.crs)
        if not sites.geom_type.isin(["Polygon", "MultiPolygon"]).all():
            raise ValueError("Capture sites require polygon footprints.")
        nominal = np.zeros(len(sites))
        if "surface_area" in sites:
            nominal = sites.surface_area.to_numpy(dtype=float)
            if not np.isfinite(nominal).all() or (nominal <= 0).any():
                raise ValueError("Capture site surface_area must be finite and positive.")
        if getattr(prepared, "flow_paths", None) is None:
            raise ValueError("Capture sites require the flow paths kept during preparation.")
        depressions = prepared.depression_map
        graph = depressions.capacity_graph
        if graph.leaf_labels is None:
            raise ValueError("Capture-site preprocessing requires the prepared catchment grid.")
        width = graph.leaf_labels.shape[1]
        labels, classes = graph.leaf_labels.reshape(-1), prepared.surface_mapping.reshape(-1)
        site_cells, cell_sites = _owned_cells(sites, labels, classes, prepared.transform, graph.leaf_labels.shape)

        site_count = max(len(sites), 1)
        keys, cell_elements = np.unique(labels[site_cells] * np.int64(site_count) + cell_sites, return_inverse=True)
        element_leaves, element_sites = np.divmod(keys, site_count)
        class_of_code = np.full(CODE_COUNT, -1, np.int64)
        class_of_code[list(CLASS_CODES)] = np.arange(len(CLASS_CODES))
        class_of_code[SOIL_OFFSET:SOIL_OFFSET + len(soil_classes)] = len(CLASS_CODES) + np.arange(len(soil_classes))
        class_count = len(CLASS_CODES) + len(soil_classes)
        known = class_of_code >= 0
        leaf_counts, mismatch = label_class_counts(
            labels, classes, depressions.valid_mask.reshape(-1), graph.leaf_count + 1, CODE_COUNT, NODATA,
        )
        if mismatch or leaf_counts[1:, ~known].any():
            raise ValueError("Catchment cells must have a known surface class, matching the valid mask.")
        flow_paths = prepared.flow_paths
        local, own, destinations, entries = compile_sites(
            flow_paths.flow_directions.reshape(-1), width, flow_paths.basin_sinks, flow_paths.basin_spill_cells,
            classes, class_of_code, site_cells, cell_elements.astype(np.int64), keys.size, class_count,
            _spill_entry_cells(graph, width),
        )
        direct = np.zeros((graph.leaf_count + 1, class_count), np.int64)
        np.add.at(direct.T, class_of_code[known], leaf_counts[:, known].T)
        direct[0] = 0  # cells draining straight outside generate no modelled runoff
        np.subtract.at(direct, element_leaves, local)

        cell_area = depressions.pixel_area_m2
        element_areas = own.sum(axis=1) * cell_area
        mapped = np.bincount(element_sites, weights=element_areas, minlength=len(sites))
        absent = np.count_nonzero(mapped == 0)
        if absent:
            logger.warning(
                "%s capture sites cover no retained-catchment ground cells; their capacity is unused.", absent,
            )
        denominators = np.maximum(nominal, mapped)[element_sites]
        footprint_areas = own * cell_area
        return cls(
            len(sites), tuple(soil_classes),
            CaptureElements(element_leaves, destinations, entries),
            element_sites, element_areas, element_areas / denominators,
            local * cell_area, footprint_areas, footprint_areas / denominators[:, None], direct * cell_area,
        )

    def site_vector(self, values: ArrayLike | None, name: str) -> NDArray[np.float64]:
        """A per-site capacity vector in m3 (zeros for None), validated."""
        vector = np.zeros(self.site_count) if values is None else np.asarray(values, dtype=np.float64)
        if vector.shape != (self.site_count,) or not np.isfinite(vector).all() or (vector < 0).any():
            raise ValueError(f"{name} must be a finite nonnegative vector in site order.")
        return vector

    def runoff(self, depths_m: NDArray[np.float64]) -> "SiteRunoff":
        """An event's runoff for a depth per class (CLASS_CODES, then soil classes); independent of capacities."""
        return SiteRunoff(
            (self.direct_areas_m2 * depths_m).sum(axis=1), (self.local_areas_m2 * depths_m).sum(axis=1),
            self.footprint_areas_m2 * depths_m,
        )

    def inflows(
        self, runoff: "SiteRunoff", footprint_m3: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Direct volume per leaf ID, volume entering each element, and each element's footprint capture.

        footprint_m3 is the footprint capacity per site.
        """
        captured = np.minimum(
            runoff.footprint_m3, footprint_m3[self.element_sites, None] * self.footprint_weights,
        ).sum(axis=1)
        return runoff.direct_m3, np.maximum(runoff.local_m3 - captured, 0.0), captured


@dataclass(frozen=True)
class SiteRunoff:
    """Runoff per leaf ID reaching its pond past no site, per element, and on each element's cells per class."""

    direct_m3: NDArray[np.float64]
    local_m3: NDArray[np.float64]
    footprint_m3: NDArray[np.float64]

    @property
    def generated_m3(self) -> float:
        return math.fsum((*self.direct_m3, *self.local_m3))


def _geometry_cells(geometry, shape, transform):
    """Rasterize only a geometry's local window, including rotated grids."""
    inverse = ~transform
    corners = [inverse * (x, y) for x, y in geometry.envelope.exterior.coords]
    columns, rows = np.asarray(corners).T
    left, top = np.floor([columns.min(), rows.min()]).astype(int)
    right, bottom = np.ceil([columns.max(), rows.max()]).astype(int)
    left, top = max(left, 0), max(top, 0)
    right, bottom = min(right, shape[1]), min(bottom, shape[0])
    if right <= left or bottom <= top:
        return np.array([], dtype=int), np.array([], dtype=int)
    window = Window(left, top, right - left, bottom - top)
    mask = geometry_mask(
        [geometry], out_shape=(bottom - top, right - left),
        transform=window_transform(window, transform), invert=True,
    )
    rr, cc = np.nonzero(mask)
    return rr + top, cc + left


def _owned_cells(sites, labels, classes, transform, shape):
    """Sorted cells of retained catchments covered by the sites, outside roofs, and the first site covering each."""
    cells, owners = [np.empty(0, np.int64)], [np.empty(0, np.int64)]
    for index, geometry in enumerate(sites.geometry):
        rows, cols = _geometry_cells(geometry, shape, transform)
        cells.append(rows.astype(np.int64) * shape[1] + cols)
        owners.append(np.full(rows.size, index, np.int64))
    cells, owners = np.concatenate(cells), np.concatenate(owners)
    keep = (labels[cells] > 0) & ~np.isin(classes[cells], ROOF_CODES)
    cells, owners = cells[keep], owners[keep]
    order = np.lexsort((owners, cells))
    cells, owners = cells[order], owners[order]
    first = np.ones(cells.size, dtype=bool)
    first[1:] = cells[1:] != cells[:-1]
    return cells[first], owners[first]


def _spill_entry_cells(graph, width):
    """Per node ID, the cell where its spill enters the target leaf (-1 without one)."""
    cells = np.full(len(graph.nodes) + 1, -1, np.int64)
    for node in graph.nodes:
        target = node.spill_target_leaf_id
        if target:
            connection = graph.connections[node.spill_connection_id]
            row, col = connection.point_a if connection.leaf_a == target else connection.point_b
            cells[node.node_id] = row * width + col
    return cells
