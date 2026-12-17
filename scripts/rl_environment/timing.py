"""Wall-clock time per named section, summarised as count, total, median and 95th percentile."""

from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter

import numpy as np


class Timings:
    def __init__(self):
        self.seconds = defaultdict(list)

    @contextmanager
    def __call__(self, section):
        start = perf_counter()
        yield
        self.seconds[section].append(perf_counter() - start)

    def summary(self):
        return {
            section: {
                "count": len(values), "total_s": round(sum(values), 2),
                "median_ms": round(1000 * float(np.median(values)), 2),
                "p95_ms": round(1000 * float(np.percentile(values, 95)), 2),
            }
            for section, values in self.seconds.items()
        }
