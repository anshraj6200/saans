"""Descriptive analysis: seasonality, rankings, trends, pollutants."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def monthly_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Median AQI by city and calendar month (rows: city, cols: 1..12)."""
    return df.assign(month=df["date"].dt.month).pivot_table(index="city", columns="month", values="aqi", aggfunc="median")


def yearly(df: pd.DataFrame) -> pd.DataFrame:
    """Per city and year: median AQI, share of 'Poor or worse' days and coverage."""
    g = df.assign(year=df["date"].dt.year).groupby(["city", "year"])
    out = g["aqi"].agg(median="median", days="count").reset_index()
    out["pct_poor"] = g["aqi"].apply(lambda s: 100 * (s > 200).mean()).to_numpy()
    return out


def trends(df: pd.DataFrame, min_years: int = 6, min_days: int = 200) -> pd.DataFrame:
    """Theil-Sen slope of yearly median AQI (robust to outliers) + Kendall's tau p-value.

    Only full-ish years (>= min_days readings) are used; 2015 starts in May, so it is
    included only if it has enough days.
    """
    y = yearly(df)
    y = y[y["days"] >= min_days]
    rows = []
    for city, g in y.groupby("city"):
        if len(g) < min_years:
            continue
        slope, intercept, lo, hi = stats.theilslopes(g["median"], g["year"])
        tau, p = stats.kendalltau(g["year"], g["median"])
        rows.append({"city": city, "slope_per_year": slope, "lo": lo, "hi": hi, "tau": tau, "p_value": p,
                     "first_year": int(g["year"].min()), "last_year": int(g["year"].max()),
                     "first_median": float(g["median"].iloc[0]), "last_median": float(g["median"].iloc[-1])})
    return pd.DataFrame(rows).sort_values("slope_per_year")


def city_summary(df: pd.DataFrame, since: str = "2021-01-01") -> pd.DataFrame:
    """Recent-period summary per city: median AQI, % poor days, worst/best months."""
    r = df[df["date"] >= since]
    prof = monthly_profile(r)
    g = r.groupby("city")["aqi"]
    out = pd.DataFrame({
        "median": g.median(), "mean": g.mean(), "days": g.count(),
        "pct_poor": g.apply(lambda s: 100 * (s > 200).mean()),
        "pct_good_satisfactory": g.apply(lambda s: 100 * (s <= 100).mean()),
    })
    out["worst_month"] = prof.idxmax(axis=1)
    out["best_month"] = prof.idxmin(axis=1)
    out["winter_summer_ratio"] = prof[[12, 1, 11]].mean(axis=1) / prof[[6, 7, 8]].mean(axis=1)
    return out.reset_index()


def pollutant_share(df: pd.DataFrame) -> pd.Series:
    """How often each pollutant is the day's prominent one (multi-pollutant days split)."""
    p = df["pollutant"].dropna().str.split(r"\s*,\s*").explode().str.strip()
    p = p[p.isin(["PM2.5", "PM10", "O3", "CO", "NO2", "SO2", "NH3"])]
    return (100 * p.value_counts(normalize=True)).round(1)


def robust_anomalies(df: pd.DataFrame, window: int = 31, z: float = 4.0) -> pd.DataFrame:
    """Days far above the local norm: robust z-score against a rolling median and MAD."""
    out = []
    for city, g in df.groupby("city"):
        s = g.set_index("date")["aqi"].asfreq("D")
        med = s.rolling(window, center=True, min_periods=10).median()
        mad = (s - med).abs().rolling(window, center=True, min_periods=10).median()
        score = (s - med) / (1.4826 * mad.replace(0, np.nan))
        hits = score[(score > z) & (s > 150)]
        for d, sc in hits.items():
            out.append({"city": city, "date": d, "aqi": float(s[d]), "expected": float(med[d]), "z": float(sc)})
    return pd.DataFrame(out)
