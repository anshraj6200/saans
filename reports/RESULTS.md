# Saans: results

_Generated 2026-11-27 by `python -m saans.pipeline`. Data: 299,940 daily readings from 277 cities, 2015-05-01 to 2023-12-31. Models use the 127 cities with at least 1,000 days of data._

## 1. Where and when the air is worst

![Seasonal heatmap](figures/seasonal_heatmap.png)

Most polluted since 2021 (median AQI): Greater Noida (198), Bhiwadi (197), Ghaziabad (196), Delhi (195), Dharuhera (190), Gurugram (184), Faridabad (183), Noida (179).

Particulate matter is the prominent pollutant on most days: PM10 45.3%, PM2.5 33.5%, O3 9.2%, CO 8.1%.

Long-term trend (Theil-Sen slope of yearly median, 58 cities with 6+ full years): **7 improved significantly** and **1 worsened significantly** (Kendall test, p < 0.05). For the rest, the data cannot rule out "no change".

## 2. Natural experiments

![Diwali](figures/diwali.png)

**Diwali:** across 694 city-years, AQI on the day after Diwali was a median **33.0% higher** than the week before. 2020 is the exception, likely due to firecracker bans and Covid-year conditions.

![Lockdown](figures/lockdown.png)

**2020 lockdown:** raw AQI in the lockdown window (25 Mar to 31 May) was a median -37.1% lower than in 2018-19. A difference-in-differences estimate, which subtracts each city's Jan-Feb 2020 change to remove the general trend, gives **-21.3%**. 72% of 89 cities improved.

## 3. Forecasting tomorrow's AQI

Time-based split on the target date: **train 2015-2021, validate 2022, test 2023** (never touched during training or tuning).

| Next day (h=1) | MAE | RMSE | R² | Category accuracy |
|---|---|---|---|---|
| Persistence (last known day) | 23.239 | 36.542 | 0.748 | 0.707 |
| 7-day average | 27.103 | 40.147 | 0.696 | 0.655 |
| Seasonal climatology | 44.237 | 62.209 | 0.271 | 0.48 |
| LightGBM | 21.866 | 33.641 | 0.787 | 0.721 |

| One week ahead (h=7) | MAE | RMSE | R² | Category accuracy |
|---|---|---|---|---|
| Persistence (last known day) | 38.499 | 56.017 | 0.409 | 0.539 |
| 7-day average | 35.209 | 50.519 | 0.519 | 0.561 |
| Seasonal climatology | 44.231 | 62.229 | 0.271 | 0.481 |
| LightGBM | 31.748 | 45.528 | 0.61 | 0.584 |

![Models](figures/models.png)

**Same-day comparison** (n = 41,014 city-days where every model has a prediction):

| Model | MAE | RMSE | R² | Category accuracy |
|---|---|---|---|---|
| Persistence (last known day) | 23.268 | 36.519 | 0.751 | 0.707 |
| LightGBM | 21.908 | 33.623 | 0.789 | 0.72 |
| LSTM (Keras) | 22.17 | 33.742 | 0.787 | 0.713 |
| Ensemble of LightGBM + LSTM | 21.852 | 33.443 | 0.791 | 0.72 |

**Uncertainty:** quantile LightGBM models give an 80% prediction interval. On 2023 it contains the true value 80.3% of the time (next day) and 77.9% (7 days), so it is well calibrated.

![Patna](figures/patna_backtest.png)

**"Poor air tomorrow" alert** (AQI > 200), threshold tuned on 2022:

| | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| LightGBM classifier | 0.686 | 0.773 | 0.727 | 0.961 |
| Rule: "today is Poor" | 0.717 | 0.711 | 0.714 | – |

![Importance](figures/importance.png)

**Honest reading:** AQI is very persistent, so "tomorrow = today" is a strong baseline. The models' gain over it is real but modest next-day, and larger a week ahead. The biggest missing ingredient is **weather** (wind, temperature inversion, rain), which drives day-to-day swings. Adding forecasts from a weather API is the next step.

## 4. City groups (unsupervised)

K-means on each city's monthly profile (shape + level), k = 4 chosen by silhouette score ({3: 0.276, 4: 0.28, 5: 0.22, 6: 0.232}):

- **Group 0:** Polluted, winter peak in Nov
- **Group 1:** Clean, steady all year
- **Group 2:** Polluted, winter peak in Jan
- **Group 3:** Clean, winter peak in Mar
