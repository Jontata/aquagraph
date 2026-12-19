"""Per-label cell counts of the catchment label grids."""

import numpy as np

from . import kernel


@kernel
def label_counts(labels, label_count):
    """np.bincount(labels, minlength=label_count) without an int64 copy of int32 labels."""
    counts = np.zeros(label_count, np.int64)
    for label in labels:
        counts[label] += 1
    return counts
