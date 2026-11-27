import numpy as np
import pandas as pd

from saans.events import DIWALI, days_to_diwali, diwali_effect, lockdown_effect


def test_days_to_diwali_is_signed():
    d = pd.to_datetime(["2023-11-10", "2023-11-12", "2023-11-15"])
    assert days_to_diwali(d).tolist() == [-2, 0, 3]


def test_diwali_effect_detects_a_spike(toy):
    spiked = toy.copy()
    for d in DIWALI:
        spiked.loc[spiked["date"] == d + pd.Timedelta(days=1), "aqi"] *= 2
    eff = diwali_effect(spiked)
    assert (eff["jump_pct"].median() > 50)


def test_lockdown_did_isolates_the_lockdown_window(toy):
    cut = toy.copy()
    mask = (cut["date"] >= "2020-03-25") & (cut["date"] <= "2020-05-31")
    cut.loc[mask, "aqi"] *= 0.6                      # a 40% drop only during lockdown
    eff = lockdown_effect(cut).set_index("city")
    assert np.allclose(eff.loc["Alpha", "raw_change_pct"], -40, atol=6)
    base = lockdown_effect(toy).set_index("city")
    assert abs(base.loc["Alpha", "did_pct"]) < 8      # no lockdown, no effect
