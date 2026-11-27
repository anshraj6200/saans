"""Download and clean the CPCB daily AQI bulletins.

Source: Central Pollution Control Board (CPCB) daily AQI bulletins, 2015-2023,
compiled by UrbanEmissions.info (github.com/urbanemissions-info/AQI_bulletins).
Each row is one city on one day: the city-average AQI and the pollutant that drove it.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE_URL = (
    "https://raw.githubusercontent.com/urbanemissions-info/AQI_bulletins/main/"
    "data/Processed/AllIndiaBulletins_Master.csv"
)
RAW_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "AllIndiaBulletins_Master.csv"

# CPCB National AQI categories (upper bound inclusive).
CATEGORIES = [
    (50, "Good"), (100, "Satisfactory"), (200, "Moderate"),
    (300, "Poor"), (400, "Very Poor"), (500, "Severe"),
]
CATEGORY_NAMES = [name for _, name in CATEGORIES]

# Spelling variants seen in the bulletins.
CITY_FIXES = {
    "Bangalore": "Bengaluru", "Gurgaon": "Gurugram", "Calcutta": "Kolkata",
    "Bombay": "Mumbai", "Madras": "Chennai",
}
POLLUTANT_FIXES = {"OZONE": "O3", "PM 2.5": "PM2.5", "PM 10": "PM10"}


def download(path: Path = RAW_PATH) -> Path:
    """Fetch the raw CSV once and cache it under data/raw/."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCE_URL, path)
    return path


def category(aqi: float | np.ndarray) -> np.ndarray:
    """Map AQI values to CPCB category names (NaN -> None)."""
    a = np.asarray(aqi, dtype=float)
    bins = [0] + [u for u, _ in CATEGORIES]
    idx = np.digitize(a, bins[1:-1], right=True)
    out = np.array(CATEGORY_NAMES, dtype=object)[idx]
    out[np.isnan(a)] = None
    return out


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Tidy the bulletin table: one row per (city, date) with a valid AQI.

    - standardise column names, city spellings and pollutant labels
    - keep AQI values in the valid 0-500 range
    - average duplicate (city, date) rows
    """
    df = raw.rename(columns={
        "date": "date", "City": "city", "No. Stations": "n_stations",
        "Air Quality": "category_raw", "Index Value": "aqi", "Prominent Pollutant": "pollutant",
    })
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["city"] = df["city"].astype(str).str.strip().str.title().replace(CITY_FIXES)
    df["aqi"] = pd.to_numeric(df["aqi"], errors="coerce")
    df["n_stations"] = pd.to_numeric(df["n_stations"], errors="coerce")
    df["pollutant"] = (df["pollutant"].astype(str).str.upper().str.strip()
                       .replace(POLLUTANT_FIXES).replace({"NAN": np.nan, "": np.nan}))
    df = df.dropna(subset=["date", "aqi"])
    df = df[(df["aqi"] > 0) & (df["aqi"] <= 500)]
    df = (df.groupby(["city", "date"], as_index=False)
            .agg(aqi=("aqi", "mean"), n_stations=("n_stations", "max"), pollutant=("pollutant", "first")))
    df["category"] = category(df["aqi"].to_numpy())
    return df.sort_values(["city", "date"]).reset_index(drop=True)


def load(min_days: int = 0) -> pd.DataFrame:
    """Load the cleaned table, optionally keeping cities with at least `min_days` readings."""
    df = clean(pd.read_csv(download(), low_memory=False))
    if min_days:
        counts = df["city"].value_counts()
        df = df[df["city"].isin(counts[counts >= min_days].index)]
    return df.reset_index(drop=True)


def to_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex every city to a full daily calendar (missing days become NaN)."""
    parts = []
    for city, g in df.groupby("city"):
        idx = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
        s = g.set_index("date")["aqi"].reindex(idx)
        parts.append(pd.DataFrame({"city": city, "date": idx, "aqi": s.to_numpy()}))
    return pd.concat(parts, ignore_index=True)
