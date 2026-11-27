"""Group cities by the *shape* and *level* of their yearly pollution cycle."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .eda import MONTHS, monthly_profile


def cluster_cities(df: pd.DataFrame, k_range=range(3, 7), seed: int = 0) -> tuple[pd.DataFrame, dict]:
    prof = monthly_profile(df).dropna()
    shape = prof.div(prof.mean(axis=1), axis=0)                 # seasonal shape (1.0 = city average)
    X = np.column_stack([shape.to_numpy(), np.log(prof.mean(axis=1).to_numpy()) * 2])  # level weighted x2
    Xs = StandardScaler().fit_transform(X)
    scores = {k: silhouette_score(Xs, KMeans(k, n_init=20, random_state=seed).fit_predict(Xs)) for k in k_range}
    k = max(scores, key=scores.get)
    km = KMeans(k, n_init=20, random_state=seed).fit(Xs)
    xy = PCA(2, random_state=seed).fit_transform(Xs)
    out = pd.DataFrame({"city": prof.index, "cluster": km.labels_, "x": xy[:, 0], "y": xy[:, 1],
                        "level": prof.mean(axis=1).to_numpy()})
    # describe each cluster in words from its average profile
    names = {}
    for c, g in out.groupby("cluster"):
        p = prof.loc[g["city"]].mean()
        lvl = p.mean()
        swing = p.max() / p.min()
        level = "Very polluted" if lvl > 160 else "Polluted" if lvl > 110 else "Moderate" if lvl > 75 else "Clean"
        season = f"winter peak in {MONTHS[int(p.idxmax()) - 1]}" if swing > 2 else "steady all year"
        names[int(c)] = f"{level}, {season}"
    out["cluster_name"] = out["cluster"].map(names)
    return out, {"k": k, "silhouette": {int(a): round(float(b), 3) for a, b in scores.items()}, "names": names}
