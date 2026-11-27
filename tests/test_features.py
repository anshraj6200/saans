import numpy as np
import pandas as pd
import pytest

from saans.data import to_panel
from saans.features import make_features, split


@pytest.mark.parametrize("h", [1, 7])
def test_lag_features_use_only_the_past(toy, h):
    panel = to_panel(toy)
    f = make_features(panel, h).set_index(["city", "date"])
    s = toy.set_index(["city", "date"])["aqi"]
    d = pd.Timestamp("2022-06-15")
    assert f.loc[("Alpha", d), f"lag_{h}"] == pytest.approx(s[("Alpha", d - pd.Timedelta(days=h))])


@pytest.mark.parametrize("h", [1, 7])
def test_changing_future_values_does_not_change_features(toy, h):
    """Leakage test: alter every value from the forecast origin onwards; features must not move."""
    target = pd.Timestamp("2022-06-15")
    origin = target - pd.Timedelta(days=h)
    altered = toy.copy()
    altered.loc[altered["date"] > origin, "aqi"] += 999
    cols = lambda f: f.drop(columns=["target"]).set_index(["city", "date"])  # noqa: E731
    a = cols(make_features(to_panel(toy), h)).loc[("Alpha", target)]
    b = cols(make_features(to_panel(altered), h)).loc[("Alpha", target)]
    pd.testing.assert_series_equal(a, b)


def test_split_is_strictly_by_time(toy):
    tr, va, te = split(make_features(to_panel(toy), 1))
    assert tr["date"].max() <= pd.Timestamp("2021-12-31") < va["date"].min()
    assert va["date"].max() <= pd.Timestamp("2022-12-31") < te["date"].min()
    assert np.isfinite(te["target"]).all()
