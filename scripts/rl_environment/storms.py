"""One storm per simulated year: a return period, then a rainfall depth for it (Klimaatlas, RCP4.5)."""

import numpy as np

RETURN_PERIODS = np.array([1, 2, 5, 10, 20, 50, 100])
PERIOD_FIRST_YEARS = (0, 19, 49)
KLIMAATLAS_RCP45_MM = np.array([  # (p10, mean, p90) per return period, for 2011-2040, 2041-2070, 2071-2100
    [(30.83, 34.46, 39.44), (35.90, 41.13, 48.46), (43.20, 51.00, 61.97), (49.28, 59.22, 73.33),
     (55.78, 68.52, 85.83), (65.22, 81.87, 104.65), (72.98, 92.90, 120.85)],
    [(32.21, 35.89, 40.83), (38.05, 43.39, 50.61), (46.37, 54.38, 65.13), (53.33, 63.67, 77.39),
     (60.74, 73.90, 90.79), (71.38, 88.73, 110.81), (80.15, 101.20, 128.02)],
    [(32.08, 36.44, 42.09), (37.83, 43.82, 52.15), (45.99, 54.73, 67.10), (52.72, 63.90, 79.82),
     (59.90, 73.86, 93.78), (70.17, 88.67, 114.59), (78.37, 101.46, 132.60)],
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
