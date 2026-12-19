"""
Module 8: 30-day campus demand forecast with machine learning.

Why not the one-hour-ahead models in src/?
  They use lag_1, lag_24 and lag_168 (the previous hour, day and week). For a forecast 30 days ahead those
  values do not exist yet, so a model that needs them would have to feed on its own guesses 720 times in a row
  and its errors would pile up. This module is built for the 30-day horizon instead.

How it works ("direct multi-horizon" forecasting)
  * Series: total campus kWh per hour (hours with a missing building are left out, as in the ML pipeline).
  * For every forecast ORIGIN (a midnight) we only look at the 28 days BEFORE it and compute
        - profile: the median kWh for each weekday-and-hour slot,
        - level:   the typical hourly kWh of those 28 days (median of daily means),
        - trend:   the last 7 days compared with the 28 days.
  * A gradient-boosting model learns the CORRECTION to that profile for every hour up to 30 days ahead, from
    calendar features (hour, weekday, weekend), how far ahead the hour is, the profile and the trend.
  * Training rows come from many past origins, and only use targets that happened BEFORE the test period.
  * How much of the learned correction to use (none, half or all) is chosen on a VALIDATION period just before the
    test period, like the model selection in the training script in src/. If the correction does not help there, the model falls
    back to the plain 4-week profile.
  * Test: the last 30 days (14 if the data is short) are hidden. The model forecasts them in one go from the
    data before them, and the result is scored against what really happened, next to two baselines.
  * 'month' is not used as a feature: with less than a year of data the model has never seen the forecast month.

Limits (also shown in the app): no weather, no holidays, and a single holdout period is one test, not proof.
Needs scikit-learn (imported only when the forecast runs, so the app can fall back if it is missing).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

HORIZON_H = 24 * 30
HISTORY_H = 24 * 28
MIN_DAYS = 60
MAX_ORIGINS = 120
FEATURES = ["hour", "day_of_week", "is_weekend", "days_ahead", "prof_ratio", "trend_ratio"]
WEIGHTS = (0.0, 0.5, 1.0)        # share of the learned correction that is applied
MODEL_NAME = "Last-28-day profile + learned correction (gradient boosting), direct 30-day forecast"


# ------------------------------------------------------------------ data

def campus_series(df: pd.DataFrame) -> pd.Series:
    """Total campus kWh per hour. An hour is kept only if every building has a reading."""
    need = {"timestamp", "building", "kwh"}
    if not need <= set(df.columns):
        raise ValueError("The data needs the columns timestamp, building and kwh.")
    d = df[["timestamp", "building", "kwh"]].copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"]).dt.floor("h")
    n_b = d["building"].nunique()
    piv = d.pivot_table(index="timestamp", columns="building", values="kwh", aggfunc="sum")
    full = pd.date_range(piv.index.min(), piv.index.max(), freq="h")
    s = piv.reindex(full).sum(axis=1, min_count=n_b)
    s.index.name = "timestamp"
    first, last = s.first_valid_index(), s.last_valid_index()
    if first is None:
        raise ValueError("No hour has readings for all buildings, so a campus total cannot be built.")
    s = s.loc[first:last]
    if s.notna().mean() < 0.8:
        raise ValueError("More than 20% of the hours are missing a building reading. Fix the gaps first.")
    if len(s) < MIN_DAYS * 24:
        raise ValueError(f"A 30-day forecast needs at least {MIN_DAYS} days of hourly data "
                         f"(this file has {len(s) / 24:.0f}).")
    return s


# ------------------------------------------------------------------ features

def _profile(hist: np.ndarray, hist_wh: np.ndarray) -> np.ndarray:
    prof = np.full(168, np.nan)
    for k in range(168):
        x = hist[hist_wh == k]
        x = x[~np.isnan(x)]
        if len(x):
            prof[k] = np.median(x)
    if np.isnan(prof).any():
        prof = np.where(np.isnan(prof), np.nanmedian(hist), prof)
    return prof


def _levels(hist: np.ndarray) -> tuple[float, float]:
    n = len(hist) // 24 * 24
    days = hist[len(hist) - n:].reshape(-1, 24)
    daily = np.array([np.nanmean(r) if (~np.isnan(r)).any() else np.nan for r in days])
    ok = daily[~np.isnan(daily)]
    if len(ok) < 7:
        return np.nan, np.nan
    last7 = daily[-7:][~np.isnan(daily[-7:])]
    return float(np.median(ok)), float(np.median(last7)) if len(last7) else float(np.median(ok))


def _block(hist: np.ndarray, hist_wh: np.ndarray, tidx: pd.DatetimeIndex):
    """Features for the hours in tidx, using only the history before the origin. Returns (X, level) or None."""
    level, level7 = _levels(hist)
    if not np.isfinite(level) or level <= 0:
        return None
    prof = _profile(hist, hist_wh)
    hour, dow = tidx.hour.to_numpy(), tidx.dayofweek.to_numpy()
    X = pd.DataFrame({
        "hour": hour,
        "day_of_week": dow,
        "is_weekend": (dow >= 5).astype(int),
        "days_ahead": np.arange(len(tidx)) // 24,
        "prof_ratio": prof[dow * 24 + hour] / level,
        "trend_ratio": level7 / level,
    })
    return X, level


def _origins(idx: pd.DatetimeIndex, limit: int) -> list[int]:
    """Midnight positions with 28 days of history and at least 7 days of known targets before `limit`."""
    mid = np.where(idx.hour == 0)[0]
    org = [int(p) for p in mid if HISTORY_H <= p <= limit - 168]
    if len(org) > MAX_ORIGINS:
        step = int(np.ceil(len(org) / MAX_ORIGINS))
        org = org[::-1][::step][::-1]
    return org


def _training_set(v, idx, wh, limit):
    Xs, ys = [], []
    for p in _origins(idx, limit):
        end = min(p + HORIZON_H, limit)
        blk = _block(v[p - HISTORY_H:p], wh[p - HISTORY_H:p], idx[p:end])
        if blk is None:
            continue
        X, level = blk
        y = v[p:end] / level - X["prof_ratio"].to_numpy()      # what the model learns: correction to the profile
        keep = ~np.isnan(y)
        Xs.append(X[keep])
        ys.append(y[keep])
    if not Xs:
        raise ValueError("Not enough history to train the forecast model.")
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys)


def _fit(X: pd.DataFrame, y: np.ndarray):
    from sklearn.ensemble import HistGradientBoostingRegressor
    model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=250, learning_rate=0.05, max_depth=4,
                                          min_samples_leaf=30, l2_regularization=1.0, random_state=0)
    model.fit(X[FEATURES], y)
    return model


def _parts(model, hist, hist_wh, tidx):
    blk = _block(hist, hist_wh, tidx)
    if blk is None:
        raise ValueError("The last 28 days have no usable readings.")
    X, level = blk
    return X, level, model.predict(X[FEATURES])


def _combine(X, level, d, weight):
    """profile + weight x learned correction (weight 0 = plain last-28-day profile)."""
    return np.clip((X["prof_ratio"].to_numpy() + weight * d) * level, 0, None)


def _scores(a: np.ndarray, p: np.ndarray) -> dict:
    m = ~np.isnan(a)
    nz = m & (a > 1e-6)
    return dict(mae=float(np.mean(np.abs(a[m] - p[m]))),
                rmse=float(np.sqrt(np.mean((a[m] - p[m]) ** 2))),
                mape=float(100 * np.mean(np.abs(a[nz] - p[nz]) / a[nz])))


def _peaks(fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for day, g in fc.groupby(fc["timestamp"].dt.normalize()):
        top = g["predicted_kwh"].max()
        hot = g[g["predicted_kwh"] >= 0.9 * top]
        rows.append(dict(date=day.date(), weekday=day.strftime("%a"),
                         peak_start=f"{int(hot['timestamp'].dt.hour.min()):02d}:00",
                         peak_end=f"{int(hot['timestamp'].dt.hour.max()) + 1:02d}:00",
                         peak_kwh=round(float(top), 1)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ public

def _choose_weight(v, idx, wh, p_h, holdout_days):
    """Pick the correction weight on the period just BEFORE the test period (never on the test period)."""
    p_v = next((int(p) for p in np.where(idx.hour == 0)[0] if p >= p_h - holdout_days * 24), None)
    if p_v is None or p_v >= p_h or len(_origins(idx, p_v)) < 5:
        return 0.5, "Not enough history to choose on a validation period, so half of the learned correction is used.", None
    Xv, yv = _training_set(v, idx, wh, limit=p_v)
    X, level, d = _parts(_fit(Xv, yv), v[p_v - HISTORY_H:p_v], wh[p_v - HISTORY_H:p_v], idx[p_v:p_h])
    a = v[p_v:p_h]
    maes = {w: _scores(a, _combine(X, level, d, w))["mae"] for w in WEIGHTS}
    w = min(WEIGHTS, key=lambda k: (maes[k], k))
    text = {0.0: "On the validation period the learned correction did not help, so the plain last-4-week profile is used.",
            0.5: "On the validation period half of the learned correction gave the lowest error, so half is used.",
            1.0: "On the validation period the full learned correction gave the lowest error, so all of it is used."}[w]
    return w, text, {str(k): float(m) for k, m in maes.items()}


def run_forecast(df: pd.DataFrame) -> dict:
    """Same result layout as the older forecasting module, plus backtest, band and feature importance."""
    s = campus_series(df)
    idx, v = s.index, s.to_numpy(float)
    N = len(v)
    wh = (idx.dayofweek * 24 + idx.hour).to_numpy()

    # ---- 1. test period: hide the last 30 (or 14) days and forecast them from the data before
    holdout_days = 30 if N / 24 >= 100 else 14
    p_h = int(next(p for p in np.where(idx.hour == 0)[0] if p >= N - holdout_days * 24))
    actual = v[p_h:N]

    weight, selection_note, val_maes = _choose_weight(v, idx, wh, p_h, holdout_days)   # uses data before p_h only

    X_tr, y_tr = _training_set(v, idx, wh, limit=p_h)
    eval_model = _fit(X_tr, y_tr)
    X_h, level_h, d_h = _parts(eval_model, v[p_h - HISTORY_H:p_h], wh[p_h - HISTORY_H:p_h], idx[p_h:N])
    pred_h = _combine(X_h, level_h, d_h, weight)
    prof_h = _combine(X_h, level_h, d_h, 0.0)
    full_h = _combine(X_h, level_h, d_h, 1.0)

    avg_week = np.array([np.nanmean(v[:p_h][wh[:p_h] == k]) for k in range(168)])
    base_h = avg_week[wh[p_h:N]]
    scores, base_scores = _scores(actual, pred_h), _scores(actual, base_h)
    prof_scores, full_scores = _scores(actual, prof_h), _scores(actual, full_h)

    holdout = pd.DataFrame({"timestamp": idx[p_h:N], "actual_kwh": actual, "predicted_kwh": pred_h,
                            "baseline_kwh": base_h})

    ok_rel = (pred_h > 1e-6) & ~np.isnan(actual)
    rel = (actual[ok_rel] - pred_h[ok_rel]) / pred_h[ok_rel]
    q_lo, q_hi = (np.percentile(rel, 10), np.percentile(rel, 90)) if len(rel) else (-0.1, 0.1)

    importance = None
    try:
        from sklearn.inspection import permutation_importance
        ok = ~np.isnan(actual)
        y_h = actual[ok] / level_h - X_h["prof_ratio"].to_numpy()[ok]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pi = permutation_importance(eval_model, X_h[FEATURES][ok], y_h, scoring="neg_mean_absolute_error",
                                        n_repeats=5, random_state=0)
        importance = (pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean})
                      .sort_values("importance", ascending=False).reset_index(drop=True))
    except Exception:
        pass

    # ---- 2. real forecast: train on everything, predict the 30 days after the last reading
    X_all, y_all = _training_set(v, idx, wh, limit=N)
    final_model = _fit(X_all, y_all)
    tidx = pd.date_range(idx[-1] + pd.Timedelta(hours=1), periods=HORIZON_H, freq="h")
    Xf, level_f, d_f = _parts(final_model, v[N - HISTORY_H:N], wh[N - HISTORY_H:N], tidx)
    pred = _combine(Xf, level_f, d_f, weight)
    fc = pd.DataFrame({"timestamp": tidx, "predicted_kwh": pred,
                       "lower_kwh": np.clip(pred * (1 + q_lo), 0, None),
                       "upper_kwh": pred * (1 + q_hi)})

    name = (MODEL_NAME if weight > 0 else
            "Median of the last 28 days by weekday and hour (learned correction not used: it did not help on validation)")
    return dict(
        series=s, forecast=fc, peaks=_peaks(fc), scores=scores, baseline_scores=base_scores,
        profile_scores=prof_scores, full_correction_scores=full_scores, correction_weight=weight,
        selection_note=selection_note, validation_mae=val_maes,
        holdout_days=int(round((N - p_h) / 24)), holdout=holdout,
        importance=importance, model_name=name, train_rows=int(len(X_all)),
        n_origins=len(_origins(idx, N)), band_note="Approximate 80% band from the size of errors on the test period.",
    )