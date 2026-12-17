"""One storm per simulated year: a return period, then a rainfall depth for it (Klimaatlas, RCP4.5)."""

import numpy as np

RETURN_PERIODS = np.array([1, 2, 5, 10, 20, 50, 100])
PERIOD_FIRST_YEARS = (0, 19, 49)
KLIMAATLAS_RCP45_MM = np.array([  # (p10, mean, p90) per return period, for 2011-2040, 2041-2070, 2071-2100
    [(30.42, 34.86, 40.56), (37.06, 42.76, 51.95), (45.15, 54.26, 68.34), (52.09, 63.84, 82.13),
     (59.37, 74.30, 97.48), (69.51, 89.58, 120.39), (77.77, 102.52, 140.27)],
    [(31.81, 36.20, 41.96), (36.87, 43.37, 51.76), (44.60, 55.40, 67.79), (51.25, 65.27, 81.29),
     (58.34, 75.96, 96.44), (68.70, 91.32, 119.57), (76.83, 104.35, 139.33)],
    [(30.93, 36.76, 42.68), (38.45, 45.67, 54.65), (47.08, 58.16, 71.81), (54.20, 68.79, 86.57),
     (61.54, 80.26, 103.13), (71.98, 96.58, 128.26), (80.39, 110.51, 149.73)],
])
GUMBEL_P10_TO_P90 = np.log(-np.log(0.1)) - np.log(-np.log(0.9))


def draw_rainfall_mm(rng, year):
    """Return period with probability proportional to 1/RP; Gumbel depth rounded to 4 mm within 4-160 mm."""
    period = np.searchsorted(PERIOD_FIRST_YEARS, year, side="right") - 1
    weights = 1 / RETURN_PERIODS
    p10, mean, p90 = KLIMAATLAS_RCP45_MM[period, rng.choice(len(RETURN_PERIODS), p=weights / weights.sum())]
    scale = (p90 - p10) / GUMBEL_P10_TO_P90
    rainfall = rng.gumbel(mean - np.euler_gamma * scale, scale)
    return float(np.clip(round(rainfall / 4) * 4, 4, 160))
