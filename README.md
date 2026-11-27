# Saans (साँस) · India Air Quality Intelligence

**How clean is the air India breathes, what makes it worse, and can we warn people a day ahead?**

**Live dashboard:** https://anshraj6200.github.io/saans/ · **Full results:** [reports/RESULTS.md](reports/RESULTS.md)

An end-to-end data science project on **299,940 official daily AQI readings** from India's Central Pollution Control Board (CPCB), covering **277 cities from 2015 to 2023**. It covers data cleaning, exploratory analysis, statistical testing, two natural experiments (causal inference), unsupervised learning, gradient boosting, a deep-learning LSTM, uncertainty estimates, explainability, and an interactive web dashboard. Everything is tested and deployed with CI/CD.

![Patna 2023 backtest](reports/figures/patna_backtest.png)

## Key findings

| | Finding |
|---|---|
| 🎆 **Diwali** | The day after Diwali, AQI is a median **+33%** higher than the week before (694 city-years). 2020 is the only year without a jump. |
| 🏠 **2020 lockdown** | A difference-in-differences estimate puts the lockdown's effect at **-21%** AQI, after removing the general 2020 trend. 72% of 89 cities improved. |
| 📍 **Patna** | Since 2021, **43% of days were "Poor" or worse**, ranking #12 of 127 cities. Winter air is about 3x as polluted as monsoon air, and there is no significant long-term improvement. |
| 📉 **Trends** | Of 58 cities with 6+ full years, **7 improved significantly** (including Delhi and Varanasi) and 1 worsened (Theil-Sen slope, Kendall test, p < 0.05). |
| 🗺️ **City groups** | K-means on seasonal profiles finds 4 groups. North India splits into a **November-peak** group (north-west India and Delhi-NCR, the stubble-burning season) and a **January-peak** group along the central and eastern Gangetic plain (Lucknow, Varanasi, all four Bihar cities, Kolkata). |
| 🤖 **Forecasting** | Next-day forecasts reach **R² 0.79** on the unseen 2023 test year, with 80% prediction intervals that cover 80.3% of real values. |

## What's inside

| Stage | Methods | Code |
|---|---|---|
| Data engineering | Download + cache, cleaning (name fixes, valid range, de-duplication), full-calendar panel | [`data.py`](src/saans/data.py) |
| Exploratory analysis | Seasonality, rankings, pollutant mix, Theil-Sen trends + Kendall test | [`eda.py`](src/saans/eda.py) |
| Causal inference | Diwali event study; lockdown difference-in-differences | [`events.py`](src/saans/events.py) |
| Anomaly detection | Robust z-score against a rolling median/MAD; surfaces both real events and likely reporting errors | [`eda.py`](src/saans/eda.py) |
| Unsupervised learning | K-means on seasonal shape + level, k chosen by silhouette, PCA for display | [`cluster.py`](src/saans/cluster.py) |
| Feature engineering | Leakage-safe lags, rolling stats, same-week-last-year, season, days-to-Diwali | [`features.py`](src/saans/features.py) |
| Machine learning | LightGBM regression, quantile models for 80% intervals, "Poor air tomorrow" classifier, TreeSHAP importance | [`models.py`](src/saans/models.py) |
| Deep learning | Global LSTM (Keras 3, JAX backend) with a learned city embedding, plus an ensemble | [`deep.py`](src/saans/deep.py) |
| AI-generated insights | A plain-English summary written for every city from its statistics | [`insights.py`](src/saans/insights.py) |
| Software | Python package, 16 pytest tests (incl. leakage tests), TypeScript + Chart.js dashboard, GitHub Actions | [`tests/`](tests), [`web/`](web) |

## Forecasting results (test year 2023, never seen in training)

Time-based split on the target date: **train 2015-2021 · validate 2022 · test 2023**. Comparing on the same 41,014 city-days:

| Next-day model | MAE | RMSE | R² | Right AQI category |
|---|---|---|---|---|
| Persistence (last known day) | 23.3 | 36.5 | 0.751 | 71% |
| LightGBM | 21.9 | 33.6 | 0.789 | 72% |
| LSTM (Keras) | 22.2 | 33.7 | 0.787 | 71% |
| Ensemble of LightGBM + LSTM | 21.9 | 33.4 | 0.791 | 72% |

| One week ahead | MAE | RMSE | R² |
|---|---|---|---|
| Persistence (last known day) | 38.5 | 56.0 | 0.409 |
| 7-day average | 35.2 | 50.5 | 0.519 |
| Seasonal climatology | 44.2 | 62.2 | 0.271 |
| LightGBM | 31.7 | 45.5 | 0.610 |

**"Poor air tomorrow" alert** (AQI > 200): precision 69%, recall 77%, ROC-AUC 0.96. The simple rule "today is Poor" gets precision 72% and recall 71%.

**Honest reading:** AQI is very persistent, so "tomorrow = today" is a strong baseline. The models' gain is real but modest one day ahead, and larger a week ahead (R² 0.61 vs 0.52). The biggest missing input is **weather** (wind, temperature inversions, rain). Adding weather forecasts is the obvious next step.

## Design decisions worth knowing

- **No leakage.** Every feature for target day T uses data only up to T − horizon. A test changes all future values by +999 and checks that the features do not move.
- **Fair comparison.** The LSTM needs 30-day windows, so it covers slightly fewer days. All models are therefore also compared on exactly the same days.
- **Robust statistics.** Theil-Sen slopes and median/MAD z-scores resist the outliers and reporting errors common in this data.
- **Thresholds are tuned on validation data, never on test data.**
- **Difference-in-differences** for the lockdown: comparing 2020 with earlier years alone would mix the lockdown with any 2020-wide change, so each city's Jan-Feb 2020 change is subtracted.

## Run it

```bash
pip install -e ".[dev,deep]"      # Python 3.10+
python -m saans.pipeline          # downloads data, runs everything (~4 min CPU), writes web/public/data and reports/
pytest -q                         # 16 tests
cd web && npm install && npm run dev   # dashboard at http://localhost:5173/saans/
```

## Project structure

```
src/saans/        Python package: data, eda, events, cluster, features, models, deep, insights, pipeline, report
tests/            pytest suite on synthetic data (no download needed)
reports/          RESULTS.md and figures, generated by the pipeline
web/              TypeScript + Chart.js dashboard (reads the exported JSON)
.github/workflows tests -> build -> deploy to GitHub Pages
```

## Data and credits

Daily AQI bulletins published by the **Central Pollution Control Board (CPCB)**, compiled into one CSV by [UrbanEmissions.info](https://github.com/urbanemissions-info/AQI_bulletins). The raw file is downloaded at run time and not stored in this repository. Each value is a city-average AQI for the previous 24 hours, so it inherits the bulletins' gaps and occasional reporting errors.

Code: MIT License · Built by [Ansh Raj](https://anshraj6200.github.io)
