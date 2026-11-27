import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy():
    """Two synthetic cities, 2017-2023, with a winter peak and some noise."""
    rng = np.random.default_rng(0)
    rows = []
    for city, level in (("Alpha", 180), ("Beta", 70)):
        for d in pd.date_range("2017-01-01", "2023-12-31"):
            season = 1 + 0.6 * np.cos(2 * np.pi * (d.dayofyear - 15) / 365.25)
            rows.append({"city": city, "date": d, "aqi": float(np.clip(level * season + rng.normal(0, 10), 5, 500))})
    return pd.DataFrame(rows)
