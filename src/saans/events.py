"""Natural experiments: Diwali and the 2020 Covid-19 lockdown."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Diwali (Lakshmi Puja) dates, 2015-2023.
DIWALI = pd.to_datetime([
    "2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27",
    "2020-11-14", "2021-11-04", "2022-10-24", "2023-11-12",
])

LOCKDOWN = (pd.Timestamp("2020-03-25"), pd.Timestamp("2020-05-31"))


def days_to_diwali(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Signed days from each date to the nearest Diwali (negative = before)."""
    d = pd.to_datetime(pd.Series(dates)).to_numpy("datetime64[D]")
    diw = DIWALI.to_numpy("datetime64[D]")
    diffs = (d[:, None] - diw[None, :]).astype(int)
    nearest = np.abs(diffs).argmin(axis=1)
    return diffs[np.arange(len(d)), nearest]


def diwali_effect(df: pd.DataFrame, min_years: int = 3) -> pd.DataFrame:
    """Jump in AQI on the day after Diwali vs. the week before (days -10 to -4).

    The day after is used because bulletins average the previous 24 hours, so
    the night of fireworks shows up in the next day's value.
    """
    rows = []
    s = df.set_index(["city", "date"])["aqi"]
    for city in df["city"].unique():
        cs = s.loc[city]
        for d in DIWALI:
            after = cs.get(d + pd.Timedelta(days=1))
            before = cs.reindex(pd.date_range(d - pd.Timedelta(days=10), d - pd.Timedelta(days=4))).dropna()
            if after is not None and not np.isnan(after) and len(before) >= 4:
                rows.append({"city": city, "year": d.year, "before": before.mean(), "after": float(after)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["jump"] = out["after"] - out["before"]
    out["jump_pct"] = 100 * out["jump"] / out["before"]
    keep = out.groupby("city")["year"].transform("count") >= min_years
    return out[keep].reset_index(drop=True)


def lockdown_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Difference-in-differences estimate of the 2020 lockdown's effect on AQI.

    For each city: (lockdown window 2020 - same window in 2018-19)
                 - (Jan-Feb 2020 - Jan-Feb 2018-19).
    Subtracting the pre-lockdown change removes any general 2020 trend, so what
    is left is closer to the lockdown's own effect.
    """
    d = df.assign(year=df["date"].dt.year, md=df["date"].dt.strftime("%m-%d"))
    start, end = LOCKDOWN[0].strftime("%m-%d"), LOCKDOWN[1].strftime("%m-%d")
    in_lock = (d["md"] >= start) & (d["md"] <= end)
    in_pre = d["md"] <= "02-28"
    rows = []
    for city, g in d.groupby("city"):
        def m(mask, years):
            v = g.loc[mask.loc[g.index] & g["year"].isin(years), "aqi"]
            return v.mean() if len(v) >= 20 else np.nan
        lock20, lockbase = m(in_lock, [2020]), m(in_lock, [2018, 2019])
        pre20, prebase = m(in_pre, [2020]), m(in_pre, [2018, 2019])
        if np.isnan([lock20, lockbase, pre20, prebase]).any():
            continue
        rows.append({"city": city, "lockdown_2020": lock20, "lockdown_baseline": lockbase,
                     "pre_2020": pre20, "pre_baseline": prebase,
                     "raw_change_pct": 100 * (lock20 - lockbase) / lockbase,
                     "did": (lock20 - lockbase) - (pre20 - prebase),
                     "did_pct": 100 * ((lock20 - lockbase) - (pre20 - prebase)) / lockbase})
    return pd.DataFrame(rows)
