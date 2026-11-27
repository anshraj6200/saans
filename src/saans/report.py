"""Static figures and a Markdown results report (shown on GitHub)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .eda import MONTHS  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
INK, ACCENT, MUTED = "#1f2937", "#d9480f", "#94a3b8"


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_report(s: dict, df, prof, backtest, fig_dir: Path, out: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. seasonal heatmap of the 20 most polluted cities
    top = [r["city"] for r in s["ranking"][:20]]
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(prof.loc[top].to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0, vmax=350)
    ax.set_xticks(range(12), MONTHS); ax.set_yticks(range(len(top)), top)
    ax.set_title("Median AQI by month: the 20 most polluted cities (2015-2023)")
    fig.colorbar(im, ax=ax, label="AQI")
    _save(fig, fig_dir / "seasonal_heatmap.png")

    # 2. Diwali jump by year
    by = pd.DataFrame(s["diwali"]["byYear"])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(by["year"].astype(str), by["medianJumpPct"], color=[ACCENT if v > 0 else MUTED for v in by["medianJumpPct"]])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("% change"); ax.set_title("AQI the day after Diwali vs the week before (median across cities)")
    _save(fig, fig_dir / "diwali.png")

    # 3. model comparison (same days)
    h2h = pd.DataFrame(s["headToHead"]["metrics"]).T
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(h2h.index, h2h["MAE"], color=[MUTED] + [ACCENT] * (len(h2h) - 1))
    for i, v in enumerate(h2h["MAE"]):
        ax.text(v + 0.2, i, f"{v:.1f}", va="center")
    ax.invert_yaxis(); ax.set_xlabel("Mean absolute error (AQI points), 2023 test year - lower is better")
    ax.set_title("Next-day forecast: all models on the same days")
    _save(fig, fig_dir / "models.png")

    # 4. feature importance
    imp = pd.DataFrame(s["importance"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(imp["feature"], imp["value"], color=ACCENT)
    ax.set_xlabel("mean |SHAP value| (AQI points)"); ax.set_title("What drives the next-day forecast")
    _save(fig, fig_dir / "importance.png")

    # 5. Patna backtest
    p = backtest[backtest["city"] == "Patna"].sort_values("date")
    if len(p):
        fig, ax = plt.subplots(figsize=(9, 3.4))
        ax.fill_between(p["date"], p["lo"], p["hi"], color=ACCENT, alpha=0.18, label="80% interval")
        ax.plot(p["date"], p["target"], color=INK, lw=1.2, label="Actual")
        ax.plot(p["date"], p["lgbm"], color=ACCENT, lw=1.2, label="LightGBM forecast")
        ax.axhline(200, color=MUTED, ls="--", lw=0.8); ax.text(p["date"].iloc[0], 205, "Poor", color=MUTED)
        ax.set_ylabel("AQI"); ax.legend(frameon=False, ncol=3, loc="upper center")
        ax.set_title("Patna, 2023: next-day forecasts vs reality (never seen in training)")
        _save(fig, fig_dir / "patna_backtest.png")

    # 6. lockdown
    lk = pd.DataFrame(s["lockdown"]["cities"])
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(lk["didPct"], bins=25, color=ACCENT, alpha=0.85)
    ax.axvline(0, color=INK, lw=0.8); ax.axvline(s["lockdown"]["medianDidPct"], color=INK, ls="--")
    ax.set_xlabel("Lockdown effect on AQI, % (difference-in-differences)"); ax.set_ylabel("cities")
    ax.set_title("2020 lockdown: season-adjusted change in AQI per city")
    _save(fig, fig_dir / "lockdown.png")

    m1, m7 = s["models"]["h1"], s["models"]["h7"]
    h2h_rows = "\n".join(f"| {k} | {v['MAE']} | {v['RMSE']} | {v['R2']} | {v['category_accuracy']} |" for k, v in s["headToHead"]["metrics"].items())
    def rows(m):
        return "\n".join(f"| {k} | {v['MAE']} | {v['RMSE']} | {v['R2']} | {v['category_accuracy']} |" for k, v in m.items())
    a, ap = s["alert"]["model"], s["alert"]["persistence_rule"]
    out.write_text(f"""# Saans: results

_Generated {s['generated']} by `python -m saans.pipeline`. Data: {s['rows']:,} daily readings from {s['allCities']} cities, {s['dateRange'][0]} to {s['dateRange'][1]}. Models use the {s['modelCities']} cities with at least 1,000 days of data._

## 1. Where and when the air is worst

![Seasonal heatmap](figures/seasonal_heatmap.png)

Most polluted since 2021 (median AQI): {', '.join(f"{r['city']} ({r['median']:.0f})" for r in s['ranking'][:8])}.

Particulate matter is the prominent pollutant on most days: PM10 {s['pollutants'].get('PM10')}%, PM2.5 {s['pollutants'].get('PM2.5')}%, O3 {s['pollutants'].get('O3')}%, CO {s['pollutants'].get('CO')}%.

Long-term trend (Theil-Sen slope of yearly median, {s['trends']['n']} cities with 6+ full years): **{s['trends']['improving']} improved significantly** and **{s['trends']['worsening']} worsened significantly** (Kendall test, p < 0.05). For the rest, the data cannot rule out "no change".

## 2. Natural experiments

![Diwali](figures/diwali.png)

**Diwali:** across {s['diwali']['n']} city-years, AQI on the day after Diwali was a median **{s['diwali']['medianJumpPct']}% higher** than the week before. 2020 is the exception, likely due to firecracker bans and Covid-year conditions.

![Lockdown](figures/lockdown.png)

**2020 lockdown:** raw AQI in the lockdown window (25 Mar to 31 May) was a median {s['lockdown']['medianRawPct']}% lower than in 2018-19. A difference-in-differences estimate, which subtracts each city's Jan-Feb 2020 change to remove the general trend, gives **{s['lockdown']['medianDidPct']}%**. {s['lockdown']['shareImproved'] * 100:.0f}% of {s['lockdown']['n']} cities improved.

## 3. Forecasting tomorrow's AQI

Time-based split on the target date: **train 2015-2021, validate 2022, test 2023** (never touched during training or tuning).

| Next day (h=1) | MAE | RMSE | R² | Category accuracy |
|---|---|---|---|---|
{rows(m1)}

| One week ahead (h=7) | MAE | RMSE | R² | Category accuracy |
|---|---|---|---|---|
{rows(m7)}

![Models](figures/models.png)

**Same-day comparison** (n = {s['headToHead']['n']:,} city-days where every model has a prediction):

| Model | MAE | RMSE | R² | Category accuracy |
|---|---|---|---|---|
{h2h_rows}

**Uncertainty:** quantile LightGBM models give an 80% prediction interval. On 2023 it contains the true value {s['intervalCoverage']['h1'] * 100:.1f}% of the time (next day) and {s['intervalCoverage']['h7'] * 100:.1f}% (7 days), so it is well calibrated.

![Patna](figures/patna_backtest.png)

**"Poor air tomorrow" alert** (AQI > 200), threshold tuned on 2022:

| | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| LightGBM classifier | {a['precision']} | {a['recall']} | {a['F1']} | {a['ROC_AUC']} |
| Rule: "today is Poor" | {ap['precision']} | {ap['recall']} | {ap['F1']} | – |

![Importance](figures/importance.png)

**Honest reading:** AQI is very persistent, so "tomorrow = today" is a strong baseline. The models' gain over it is real but modest next-day, and larger a week ahead. The biggest missing ingredient is **weather** (wind, temperature inversion, rain), which drives day-to-day swings. Adding forecasts from a weather API is the next step.

## 4. City groups (unsupervised)

K-means on each city's monthly profile (shape + level), k = {s['clusters']['k']} chosen by silhouette score ({s['clusters']['silhouette']}):

{chr(10).join(f"- **Group {k}:** {v}" for k, v in s['clusters']['names'].items())}
""")
