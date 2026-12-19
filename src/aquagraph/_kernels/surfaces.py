"""Cell counts per catchment label and surface class."""

import numpy as np

from . import kernel


@kernel
def label_class_counts(labels, classes, valid, label_count, class_count, nodata):
    """Cells per (label, class), and whether a cell's validity disagrees with a NoData class."""
    counts = np.zeros((label_count, class_count), np.int64)
    for cell in range(labels.size):
        if valid[cell] == (classes[cell] == nodata):
            return counts, True
        counts[labels[cell], classes[cell]] += 1
    return counts, False
