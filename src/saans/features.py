"""Leakage-safe features for forecasting AQI `horizon` days ahead.

Every feature for target date T is computed only from data up to the
forecast origin T - horizon. Tests check this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .events import days_to_diwali

LAGS = [0, 1, 2, 6, 13]          # relative to the forecast origin (0 = latest known day)
WINDOWS = [7, 30]

SPLITS = {"train_end": "2021-12-31", "valid_end": "2022-12-31"}  # test = 2023


def make_features(panel: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Build one row per (city, target date) from a full-calendar panel."""
    out = []
    for city, g in panel.groupby("city", sort=False):
        s = g.set_index("date")["aqi"].asfreq("D")
        f = pd.DataFrame(index=s.index)
        # value known at the forecast origin = target date - horizon
        origin = s.shift(horizon)
        for lag in LAGS:
            f[f"lag_{lag + horizon}"] = origin.shift(lag)
        for w in WINDOWS:
            f[f"mean_{w}"] = origin.rolling(w, min_periods=max(3, w // 3)).mean()
        f["std_7"] = origin.rolling(7, min_periods=3).std()
        f["trend_7"] = origin - origin.shift(6)
        # same season last year: mean around (target - 365 days)
        f["last_year"] = s.shift(365).rolling(7, center=True, min_periods=3).mean()
        f["missing_7"] = origin.isna().rolling(7, min_periods=1).sum()
        doy = f.index.dayofyear.to_numpy()
        f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        f["month"] = f.index.month
        f["dow"] = f.index.dayofweek
        f["diwali_days"] = np.clip(days_to_diwali(f.index), -20, 20)
        f["horizon"] = horizon
        f["city"] = city
        f["target"] = s
        out.append(f.reset_index(names="date"))
    feat = pd.concat(out, ignore_index=True)
    feat["city"] = feat["city"].astype("category")
    return feat




def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("date", "target")]


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Time-based split on the target date: train <= 2021, valid = 2022, test = 2023."""
    d = df.dropna(subset=["target"])
    d = d[d[[c for c in d.columns if c.startswith("lag_")]].notna().any(axis=1)]
    tr = d[d["date"] <= SPLITS["train_end"]]
    va = d[(d["date"] > SPLITS["train_end"]) & (d["date"] <= SPLITS["valid_end"])]
    te = d[d["date"] > SPLITS["valid_end"]]
    return tr, va, te
