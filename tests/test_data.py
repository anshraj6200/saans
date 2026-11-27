import numpy as np
import pandas as pd

from saans.data import category, clean, to_panel


def test_category_bands_match_cpcb():
    got = category(np.array([1, 50, 51, 100, 101, 200, 201, 300, 301, 400, 401, 500, np.nan]))
    assert list(got[:-1]) == ["Good", "Good", "Satisfactory", "Satisfactory", "Moderate", "Moderate",
                              "Poor", "Poor", "Very Poor", "Very Poor", "Severe", "Severe"]
    assert got[-1] is None


def test_clean_fixes_names_ranges_and_duplicates():
    raw = pd.DataFrame({
        "date": ["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-03", "bad"],
        "City": [" bangalore", "Bengaluru", "Bengaluru", "Bengaluru", "Bengaluru"],
        "No. Stations": [3, 4, 3, 3, 3], "Air Quality": ["x"] * 5,
        "Index Value": [100, 120, 900, 80, 50], "Prominent Pollutant": ["OZONE", "PM2.5", "PM10", None, "CO"],
    })
    df = clean(raw)
    assert df["city"].unique().tolist() == ["Bengaluru"]
    assert len(df) == 2                      # 900 is out of range, 'bad' date dropped, duplicate averaged
    assert df.iloc[0]["aqi"] == 110
    assert df.iloc[0]["category"] == "Moderate"


def test_panel_fills_calendar_gaps():
    df = pd.DataFrame({"city": ["A", "A"], "date": pd.to_datetime(["2020-01-01", "2020-01-04"]), "aqi": [1.0, 4.0]})
    p = to_panel(df)
    assert len(p) == 4 and p["aqi"].isna().sum() == 2
