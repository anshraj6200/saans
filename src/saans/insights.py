"""Turn the numbers for one city into a short plain-English summary."""
from __future__ import annotations

from .eda import MONTHS


def city_insight(name: str, s: dict, trend: dict | None, diwali: float | None, lockdown: float | None,
                 rank: int, n_cities: int) -> str:
    parts = [
        f"Since 2021, {name}'s median AQI is {s['median']:.0f} and {s['pct_poor']:.0f}% of days were "
        f"'Poor' or worse, ranking #{rank} most polluted of {n_cities} cities.",
        f"Air is worst in {MONTHS[int(s['worst_month']) - 1]} and cleanest in {MONTHS[int(s['best_month']) - 1]}",
    ]
    r = s.get("winter_summer_ratio")
    parts[-1] += (f"; winter air is {r:.1f}x as polluted as monsoon air." if r and r > 1.5 else ".")
    if trend:
        if trend["p_value"] < 0.1 and trend["slope_per_year"] < 0:
            parts.append(f"It has improved by about {-trend['slope_per_year']:.0f} AQI points a year since {int(trend['first_year'])}.")
        elif trend["p_value"] < 0.1:
            parts.append(f"It has worsened by about {trend['slope_per_year']:.0f} AQI points a year since {int(trend['first_year'])}.")
        else:
            parts.append(f"There is no clear long-term improvement since {int(trend['first_year'])}.")
    if diwali is not None and diwali > 10:
        parts.append(f"The day after Diwali is typically {diwali:.0f}% worse than the week before.")
    if lockdown is not None and lockdown < -5:
        parts.append(f"The 2020 lockdown cut AQI by about {-lockdown:.0f}% after adjusting for the season.")
    return " ".join(parts)
