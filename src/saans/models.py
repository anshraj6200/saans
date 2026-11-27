"""Baselines, gradient boosting, quantile intervals and a 'Poor day' alert classifier."""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from .features import feature_columns
from .metrics import coverage, regression_metrics

warnings.filterwarnings("ignore", message=".*eval_set.*")

PARAMS = dict(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def baselines(tr: pd.DataFrame, te: pd.DataFrame, horizon: int) -> dict[str, np.ndarray]:
    """Naive forecasts every model must beat."""
    clim = (tr.assign(doy=tr["date"].dt.dayofyear).groupby(["city", "doy"], observed=True)["target"].mean())
    key = pd.MultiIndex.from_arrays([te["city"].astype(str), te["date"].dt.dayofyear])
    clim.index = pd.MultiIndex.from_arrays([clim.index.get_level_values(0).astype(str), clim.index.get_level_values(1)])
    c = clim.reindex(key).to_numpy()
    # fall back to the city's training median when a series has no recent reading
    city_med = tr.groupby("city", observed=True)["target"].median()
    fallback = te["city"].map(city_med).astype(float).fillna(tr["target"].median()).to_numpy()
    persistence = te[f"lag_{horizon}"].fillna(te["mean_7"]).fillna(pd.Series(fallback, index=te.index)).to_numpy()
    seven = te["mean_7"].fillna(te[f"lag_{horizon}"]).fillna(pd.Series(fallback, index=te.index)).to_numpy()
    return {
        "Persistence (last known day)": persistence,
        "7-day average": seven,
        "Seasonal climatology": np.where(np.isnan(c), fallback, c),
    }


def fit_lgbm(tr, va, objective="regression_l1", alpha=None):
    cols = feature_columns(tr)
    params = {**PARAMS, "objective": objective}
    if alpha is not None:
        params["alpha"] = alpha
    m = lgb.LGBMRegressor(**params)
    m.fit(tr[cols], tr["target"], eval_set=[(va[cols], va["target"])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def importance(model, df: pd.DataFrame, n: int = 5000) -> pd.Series:
    """Mean |SHAP value| per feature, using LightGBM's built-in TreeSHAP."""
    cols = feature_columns(df)
    sample = df[cols].sample(min(n, len(df)), random_state=0)
    contrib = model.predict(sample, pred_contrib=True)[:, :-1]
    return pd.Series(np.abs(contrib).mean(axis=0), index=cols).sort_values(ascending=False)


def fit_alert(tr, va):
    """Classifier: will tomorrow be 'Poor' or worse (AQI > 200)?"""
    cols = feature_columns(tr)
    m = lgb.LGBMClassifier(**{**PARAMS, "objective": "binary"})
    m.fit(tr[cols], (tr["target"] > 200).astype(int), eval_set=[(va[cols], (va["target"] > 200).astype(int))],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    # choose the threshold that maximises F1 on validation, never on test
    pv = m.predict_proba(va[cols])[:, 1]
    yv = (va["target"] > 200).astype(int)
    grid = np.linspace(0.1, 0.9, 81)
    thr = float(grid[np.argmax([f1_score(yv, pv >= t) for t in grid])])
    return m, thr


def alert_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict[str, float]:
    pred = score >= thr
    return {"precision": float(precision_score(y, pred)), "recall": float(recall_score(y, pred)),
            "F1": float(f1_score(y, pred)), "ROC_AUC": float(roc_auc_score(y, score)),
            "PR_AUC": float(average_precision_score(y, score)), "threshold": thr}


def evaluate(tr, va, te, horizon: int) -> dict:
    cols = feature_columns(tr)
    res = {name: regression_metrics(te["target"], p) for name, p in baselines(tr, te, horizon).items()}
    med = fit_lgbm(tr, va)
    p = med.predict(te[cols])
    res["LightGBM"] = regression_metrics(te["target"], p)
    lo = fit_lgbm(tr, va, "quantile", 0.1).predict(te[cols])
    hi = fit_lgbm(tr, va, "quantile", 0.9).predict(te[cols])
    lo, hi = np.minimum(lo, p), np.maximum(hi, p)
    return {"metrics": res, "model": med, "pred": p, "lo": lo, "hi": hi,
            "interval_coverage_80": coverage(te["target"], lo, hi)}
