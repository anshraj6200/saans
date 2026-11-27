"""A global LSTM forecaster (Keras 3, JAX backend).

One model for all cities: it reads the last 30 days of (log) AQI plus season
signals and a learned city embedding, and predicts the next day.
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .features import SPLITS  # noqa: E402

SEQ = 30


def build_windows(panel: pd.DataFrame, cities: list[str]):
    """Sliding 30-day windows. Missing days are forward-filled inside a window and flagged."""
    X, C, Y, D, CN = [], [], [], [], []
    cidx = {c: i for i, c in enumerate(cities)}
    for city, g in panel.groupby("city", sort=False):
        if city not in cidx:
            continue
        s = g.set_index("date")["aqi"].asfreq("D")
        miss = s.isna().to_numpy().astype("float32")
        v = np.log1p(s.ffill().to_numpy())
        doy = s.index.dayofyear.to_numpy()
        ss, cc = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        target = np.log1p(s.to_numpy())
        for t in range(SEQ, len(s)):
            if np.isnan(target[t]) or np.isnan(v[t - SEQ:t]).any() or miss[t - SEQ:t].mean() > 0.3:
                continue
            X.append(np.stack([v[t - SEQ:t], miss[t - SEQ:t], ss[t - SEQ:t], cc[t - SEQ:t]], axis=1))
            C.append(cidx[city]); Y.append(target[t]); D.append(s.index[t]); CN.append(city)
    return (np.asarray(X, "float32"), np.asarray(C, "int32"), np.asarray(Y, "float32"),
            pd.to_datetime(D), np.asarray(CN))


def build_model(n_cities: int) -> keras.Model:
    seq = keras.Input((SEQ, 4), name="sequence")
    city = keras.Input((1,), dtype="int32", name="city")
    e = keras.layers.Flatten()(keras.layers.Embedding(n_cities, 8)(city))
    h = keras.layers.LSTM(64)(seq)
    h = keras.layers.Concatenate()([h, e])
    h = keras.layers.Dense(64, activation="relu")(h)
    h = keras.layers.Dropout(0.1)(h)
    out = keras.layers.Dense(1)(h)
    m = keras.Model([seq, city], out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="huber")
    return m


def train_and_predict(panel: pd.DataFrame, cities: list[str], epochs: int = 8, seed: int = 7):
    keras.utils.set_random_seed(seed)
    X, C, Y, D, CN = build_windows(panel, cities)
    tr = D <= SPLITS["train_end"]
    va = (D > SPLITS["train_end"]) & (D <= SPLITS["valid_end"])
    te = D > SPLITS["valid_end"]
    # predict the change from the last known day: an easier, better-scaled target
    last = X[:, -1, 0]
    m = build_model(len(cities))
    m.fit([X[tr], C[tr]], Y[tr] - last[tr], validation_data=([X[va], C[va]], Y[va] - last[va]),
          epochs=epochs, batch_size=1024, verbose=2,
          callbacks=[keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])
    pred = np.expm1(m.predict([X[te], C[te]], batch_size=4096, verbose=0).ravel() + last[te])
    return pd.DataFrame({"city": CN[te], "date": D[te], "lstm": pred}), m
