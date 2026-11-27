"""Run the full Saans pipeline: data -> analysis -> models -> dashboard data + report.

    python -m saans.pipeline            # everything (about 5 minutes on a laptop CPU)
    python -m saans.pipeline --no-deep  # skip the LSTM
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import cluster, data, eda, events, features, insights, models
from .metrics import regression_metrics

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web" / "public" / "data"
FIG = ROOT / "reports" / "figures"
BIHAR = ["Patna", "Gaya", "Muzaffarpur", "Hajipur"]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def r(x, n=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def run(deep: bool = True, min_days: int = 1000) -> dict:
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)  # noqa: E731

    full = data.load()
    df = data.load(min_days=min_days)
    panel = data.to_panel(df)
    cities = sorted(df["city"].unique())
    log(f"{len(full):,} readings, {full['city'].nunique()} cities; modelling {len(cities)} cities with >= {min_days} days")

    # ---------- analysis ----------
    summ = eda.city_summary(df).set_index("city")
    summ["rank"] = summ["median"].rank(ascending=False, method="min").astype(int)
    tr_df = eda.trends(df).set_index("city")
    dw = events.diwali_effect(df)
    dw_city = dw.groupby("city")["jump_pct"].median()
    lk = events.lockdown_effect(df).set_index("city")
    clus, clus_meta = cluster.cluster_cities(df)
    clus = clus.set_index("city")
    anom = eda.robust_anomalies(df)
    yearly = eda.yearly(df)
    prof = eda.monthly_profile(df)
    log("analysis done")

    # ---------- models ----------
    out_models = {}
    backtest = None
    for h in (1, 7):
        f = features.make_features(panel, h)
        tr, va, te = features.split(f)
        res = models.evaluate(tr, va, te, h)
        out_models[h] = res
        if h == 1:
            imp = models.importance(res["model"], te)
            alert_m, thr = models.fit_alert(tr, va)
            score = alert_m.predict_proba(te[features.feature_columns(te)])[:, 1]
            y = (te["target"] > 200).astype(int).to_numpy()
            pers = te["lag_1"].fillna(te["mean_7"]).fillna(0).to_numpy()
            alert = {"model": models.alert_metrics(y, score, thr),
                     "persistence_rule": models.alert_metrics(y, (pers > 200).astype(float), 0.5)}
            backtest = te[["city", "date", "target"]].assign(lgbm=res["pred"], lo=res["lo"], hi=res["hi"],
                                                            persistence=models.baselines(tr, te, 1)["Persistence (last known day)"])
            backtest["city"] = backtest["city"].astype(str)
        log(f"LightGBM h={h}: {res['metrics']['LightGBM']}")

    if deep:
        from . import deep as deep_mod
        lstm_pred, _ = deep_mod.train_and_predict(panel, cities)
        backtest = backtest.merge(lstm_pred, on=["city", "date"], how="left")
        log("LSTM done")

    # Head-to-head on exactly the same days (where every model has a prediction).
    bt = backtest.dropna(subset=["lstm"]) if deep else backtest
    common = {"Persistence (last known day)": bt["persistence"], "LightGBM": bt["lgbm"]}
    if deep:
        common["LSTM (Keras)"] = bt["lstm"]
        common["Ensemble of LightGBM + LSTM"] = (bt["lgbm"] + bt["lstm"]) / 2
    head2head = {k: regression_metrics(bt["target"], v) for k, v in common.items()}
    head2head_n = int(len(bt))

    # ---------- export: national summary ----------
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "city").mkdir(exist_ok=True)
    ranking = summ.sort_values("median", ascending=False)

    city_rows = []
    for c in cities:
        s = summ.loc[c].to_dict() if c in summ.index else None
        if s is None:
            continue
        tr_c = tr_df.loc[c].to_dict() if c in tr_df.index else None
        text = insights.city_insight(c, s, tr_c, dw_city.get(c), lk["did_pct"].get(c) if c in lk.index else None,
                                     int(s["rank"]), len(summ))
        city_rows.append({"slug": slug(c), "name": c, "median": r(s["median"], 0), "pctPoor": r(s["pct_poor"]),
                          "rank": int(s["rank"]), "cluster": int(clus.loc[c, "cluster"]) if c in clus.index else None,
                          "bihar": c in BIHAR, "insight": text})

        g = df[df["city"] == c].set_index("date")["aqi"].asfreq("D")
        bt_c = backtest[backtest["city"] == c].sort_values("date")
        an_c = anom[anom["city"] == c].sort_values("z", ascending=False).head(8)
        city_json = {
            "name": c, "insight": text, "stats": {k: r(v) for k, v in s.items() if k != "rank"}, "rank": int(s["rank"]),
            "start": g.index[0].strftime("%Y-%m-%d"),
            "daily": [None if np.isnan(v) else int(round(v)) for v in g.to_numpy()],
            "monthly": [r(prof.loc[c].get(m), 0) for m in range(1, 13)],
            "yearly": [{"year": int(y), "median": r(m_, 0), "pctPoor": r(p)} for y, m_, p in
                       yearly[yearly["city"] == c][["year", "median", "pct_poor"]].itertuples(index=False)],
            "trend": {k: r(v, 2) for k, v in tr_c.items()} if tr_c else None,
            "diwali": r(dw_city.get(c)), "lockdown": r(lk["did_pct"].get(c)) if c in lk.index else None,
            "backtest": {"dates": bt_c["date"].dt.strftime("%Y-%m-%d").tolist(),
                         "actual": [r(v, 0) for v in bt_c["target"]], "lgbm": [r(v, 0) for v in bt_c["lgbm"]],
                         "lo": [r(v, 0) for v in bt_c["lo"]], "hi": [r(v, 0) for v in bt_c["hi"]],
                         "lstm": [r(v, 0) for v in bt_c["lstm"]] if deep else []},
            "anomalies": [{"date": d.strftime("%Y-%m-%d"), "aqi": r(a, 0), "expected": r(e, 0), "z": r(z)}
                          for d, a, e, z in an_c[["date", "aqi", "expected", "z"]].itertuples(index=False)],
        }
        (WEB / "city" / f"{slug(c)}.json").write_text(json.dumps(city_json, separators=(",", ":")))

    dw_year = dw.groupby("year").agg(median_jump_pct=("jump_pct", "median"), cities=("city", "count")).reset_index()
    summary = {
        "generated": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "source": "CPCB daily AQI bulletins via UrbanEmissions.info (github.com/urbanemissions-info/AQI_bulletins)",
        "rows": int(len(full)), "allCities": int(full["city"].nunique()), "modelCities": len(cities),
        "dateRange": [full["date"].min().strftime("%Y-%m-%d"), full["date"].max().strftime("%Y-%m-%d")],
        "pollutants": eda.pollutant_share(full).to_dict(),
        "models": {f"h{h}": {k: {m: r(v, 3) for m, v in d.items()} for k, d in res["metrics"].items()}
                   for h, res in out_models.items()},
        "intervalCoverage": {f"h{h}": r(res["interval_coverage_80"], 3) for h, res in out_models.items()},
        "headToHead": {"n": head2head_n, "metrics": {k: {m: r(v, 3) for m, v in d.items()} for k, d in head2head.items()}},
        "alert": {k: {m: r(v, 3) for m, v in d.items()} for k, d in alert.items()},
        "importance": [{"feature": k, "value": r(v, 2)} for k, v in imp.head(12).items()],
        "diwali": {"medianJumpPct": r(dw["jump_pct"].median()), "n": int(len(dw)),
                   "byYear": [{"year": int(a), "medianJumpPct": r(b), "cities": int(c_)} for a, b, c_ in dw_year.itertuples(index=False)]},
        "lockdown": {"n": int(len(lk)), "medianRawPct": r(lk["raw_change_pct"].median()), "medianDidPct": r(lk["did_pct"].median()),
                     "shareImproved": r((lk["did"] < 0).mean(), 3),
                     "cities": [{"city": c, "didPct": r(v)} for c, v in lk["did_pct"].sort_values().items()]},
        "clusters": {**{k: v for k, v in clus_meta.items() if k != "names"}, "names": {str(k): v for k, v in clus_meta["names"].items()},
                     "points": [{"city": c, "cluster": int(row.cluster), "x": r(row.x, 3), "y": r(row.y, 3), "level": r(row.level, 0)}
                                for c, row in clus.iterrows()]},
        "ranking": [{"city": c, "median": r(row["median"], 0), "pctPoor": r(row["pct_poor"])} for c, row in ranking.iterrows()],
        "trends": {"improving": int(((tr_df["slope_per_year"] < 0) & (tr_df["p_value"] < 0.05)).sum()),
                   "worsening": int(((tr_df["slope_per_year"] > 0) & (tr_df["p_value"] < 0.05)).sum()), "n": int(len(tr_df))},
        "bihar": BIHAR,
        "cities": city_rows,
    }
    (WEB / "summary.json").write_text(json.dumps(summary, separators=(",", ":")))
    log("exported dashboard data")

    from .report import write_report
    write_report(summary, df, prof, backtest, FIG, ROOT / "reports" / "RESULTS.md")
    log("report written")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-deep", action="store_true")
    run(deep=not ap.parse_args().no_deep)


if __name__ == "__main__":
    main()
