import numpy as np

from saans.cluster import cluster_cities
from saans.eda import robust_anomalies, trends
from saans.metrics import coverage, regression_metrics


def test_regression_metrics_perfect_and_constant():
    y = np.array([50.0, 150.0, 250.0])
    m = regression_metrics(y, y)
    assert m["MAE"] == 0 and m["R2"] == 1 and m["category_accuracy"] == 1
    assert regression_metrics(y, np.full(3, 150.0))["R2"] == 0


def test_coverage():
    assert coverage([1, 2, 3, 4], [0, 0, 0, 5], [2, 2, 2, 6]) == 0.5


def test_trend_finds_a_planted_decline(toy):
    d = toy.copy()
    d["aqi"] = d["aqi"] - (d["date"].dt.year - 2017) * 12
    t = trends(d.assign(aqi=d["aqi"].clip(lower=5)), min_years=6).set_index("city")
    assert t.loc["Alpha", "slope_per_year"] < -8 and t.loc["Alpha", "p_value"] < 0.05


def test_anomaly_detector_flags_a_spike(toy):
    d = toy.copy()
    d.loc[(d["city"] == "Beta") & (d["date"] == "2021-04-10"), "aqi"] = 480
    a = robust_anomalies(d)
    assert ((a["city"] == "Beta") & (a["date"] == "2021-04-10")).any()


def test_clustering_assigns_every_city(toy):
    extra = [toy.assign(city=f"{c}{i}", aqi=toy["aqi"] * (1 + i / 10)) for i in range(4) for c in ("X",)]
    import pandas as pd
    out, meta = cluster_cities(pd.concat([toy, *extra]), k_range=range(2, 4))
    assert set(out["city"]) == {"Alpha", "Beta", "X0", "X1", "X2", "X3"}
    assert meta["k"] in (2, 3)
