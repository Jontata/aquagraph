import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rl_environment"))
from storms import KLIMAATLAS_RCP45_MM, RETURN_PERIODS, draw_rainfall_mm  # noqa: E402


def test_rain_table_holds_the_published_klimaatlas_values():
    published = KLIMAATLAS_RCP45_MM[:, np.isin(RETURN_PERIODS, (2, 10, 100))]
    np.testing.assert_array_equal(published, [
        [(35.90, 41.13, 48.46), (49.28, 59.22, 73.33), (72.98, 92.90, 120.85)],
        [(38.05, 43.39, 50.61), (53.33, 63.67, 77.39), (80.15, 101.20, 128.02)],
        [(37.83, 43.82, 52.15), (52.72, 63.90, 79.82), (78.37, 101.46, 132.60)],
    ])


def test_mean_storm_follows_the_fitted_table():
    rng = np.random.default_rng(0)
    assert abs(np.mean([draw_rainfall_mm(rng, 0) for _ in range(20000)]) - 41.65) < 0.3
