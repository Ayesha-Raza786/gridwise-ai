"""
Module 2a: Demand forecasting
Gradient boosting on calendar/time features, with an honest time-based hold-out test.

Everything here is calculated in code. No LLM is involved.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HOLDOUT_DAYS = 30
HORIZON_DAYS = 30
MIN_TRAIN_DAYS = 45


def campus_series(df: pd.DataFrame) -> pd.Series:
    """Total campus kWh per hour. Hours where any building is missing are dropped."""
    wide = df.pivot_table(index="timestamp", columns="building", values="kwh", aggfunc="sum")
    wide = wide.interpolate(limit=6, limit_area="inside")
    s = wide.sum(axis=1, min_count=wide.shape[1]).dropna()
    s.name = "kwh"
    return s


def make_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    hour, dow, doy = idx.hour.values, idx.dayofweek.values, idx.dayofyear.values
    return pd.DataFrame({
        "hour": hour,
        "dow": dow,
        "is_weekend": (dow >= 5).astype(int),
        "month_sin": np.sin(2 * np.pi * idx.month.values / 12),
        "month_cos": np.cos(2 * np.pi * idx.month.values / 12),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
    }, index=idx)


def _model():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_depth=6,
                                         min_samples_leaf=20, random_state=42)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    nz = np.abs(y_true) > 1e-6
    return dict(
        mae=float(np.mean(np.abs(err))),
        mape=float(np.mean(np.abs(err[nz]) / np.abs(y_true[nz])) * 100),
        wape=float(np.sum(np.abs(err)) / np.sum(np.abs(y_true)) * 100),
    )


def _average_week_baseline(train: pd.Series, test_idx: pd.DatetimeIndex) -> np.ndarray:
    """Simple benchmark: average kWh for the same weekday and hour in the training data."""
    key = pd.DataFrame({"dow": train.index.dayofweek, "hour": train.index.hour, "kwh": train.values})
    prof = key.groupby(["dow", "hour"])["kwh"].mean()
    return np.array([prof.get((d, h), train.mean()) for d, h in zip(test_idx.dayofweek, test_idx.hour)])



def daily_level(s: pd.Series) -> pd.Series:
    """
    Smooth demand level per day: rolling MEDIAN (about 3 weeks) of the Monday-Friday daily mean kWh.
    Using weekdays only and a median keeps weekends and one-off holidays (e.g. Eid) from
    dragging the level down.
    """
    daily = s.resample("D").mean()
    weekdays = daily[daily.index.dayofweek < 5]
    lvl = weekdays.rolling(15, center=True, min_periods=5).median()
    return lvl.reindex(daily.index).interpolate(limit_direction="both")


def project_level(s: pd.Series, lvl: pd.Series, future_days: pd.DatetimeIndex) -> pd.Series:
    """
    Level (average kWh per hour) for future days, using only the past.
    - With >= 400 days of history: same date a year earlier, scaled by the recent year-on-year ratio.
    - Otherwise: the last level plus a damped linear trend (the trend fades out over ~2 weeks).
    """
    last_day = lvl.index.max()
    lvl_last = float(lvl.iloc[-1])
    if len(lvl) >= 400:
        recent = lvl.iloc[-28:].mean()
        earlier = lvl[(lvl.index > last_day - pd.Timedelta(days=28 + 364)) &
                      (lvl.index <= last_day - pd.Timedelta(days=364))].mean()
        ratio = float(np.clip(recent / earlier, 0.7, 1.4)) if earlier and earlier > 0 else 1.0
        vals = [lvl.get(d - pd.Timedelta(days=364), np.nan) * ratio for d in future_days]
        return pd.Series(vals, index=future_days).fillna(lvl_last)
    y = lvl.iloc[-28:].values
    slope = float(np.polyfit(np.arange(len(y)), y, 1)[0]) if len(y) >= 14 else 0.0
    k = np.array([(d - last_day).days for d in future_days], dtype=float)
    level = lvl_last + slope * 14 * (1 - np.exp(-k / 14))
    return pd.Series(np.clip(level, 0.6 * lvl_last, 1.5 * lvl_last), index=future_days)


def _fit_predict(train: pd.Series, target_idx: pd.DatetimeIndex):
    """Fit on level-normalised demand, predict target_idx with a projected level."""
    lvl = daily_level(train)
    lvl_h = lvl.reindex(train.index.normalize()).values
    ok = np.isfinite(lvl_h) & (lvl_h > 0)
    model = _model().fit(make_features(train.index[ok]), train.values[ok] / lvl_h[ok])
    days = pd.DatetimeIndex(target_idx.normalize().unique())
    proj = project_level(train, lvl, days)
    level_target = proj.reindex(target_idx.normalize()).values
    return np.clip(model.predict(make_features(target_idx)) * level_target, 0, None)


def peak_windows(fc: pd.DataFrame, frac: float = 0.90) -> pd.DataFrame:
    """For each forecast day: the longest run of hours within `frac` of that day's maximum."""
    rows = []
    for day, g in fc.groupby(fc["timestamp"].dt.normalize()):
        thr = frac * g["predicted_kwh"].max()
        hit = (g["predicted_kwh"] >= thr).values
        best, cur_start, best_range = 0, None, None
        for i, h in enumerate(hit):
            if h and cur_start is None:
                cur_start = i
            if (not h or i == len(hit) - 1) and cur_start is not None:
                end = i if h else i - 1
                if end - cur_start + 1 > best:
                    best, best_range = end - cur_start + 1, (cur_start, end)
                cur_start = None
        a, b = best_range
        rows.append(dict(
            date=day.date(),
            weekday=day.strftime("%a"),
            peak_start=g["timestamp"].iloc[a].strftime("%H:%M"),
            peak_end=(g["timestamp"].iloc[b] + pd.Timedelta(hours=1)).strftime("%H:%M"),
            peak_kwh=round(float(g["predicted_kwh"].max()), 1),
            day_total_kwh=round(float(g["predicted_kwh"].sum()), 0),
        ))
    return pd.DataFrame(rows)


def run_forecast(df: pd.DataFrame, holdout_days: int = HOLDOUT_DAYS, horizon_days: int = HORIZON_DAYS) -> dict:
    s = campus_series(df)
    span_days = (s.index.max() - s.index.min()).days + 1
    if span_days < MIN_TRAIN_DAYS + 7:
        raise ValueError(
            f"Only {span_days} days of data. Forecasting needs at least {MIN_TRAIN_DAYS + 7} days "
            f"(about 2 months) to train and test fairly."
        )
    holdout_days = int(min(holdout_days, max(7, span_days // 4)))

    cut = s.index.max() - pd.Timedelta(days=holdout_days)
    train, test = s[s.index <= cut], s[s.index > cut]

    # 1) Honest evaluation: train on the past, predict the held-out last period.
    pred_test = _fit_predict(train, test.index)
    model_scores = metrics(test.values, pred_test)
    base_scores = metrics(test.values, _average_week_baseline(train, test.index))

    # 2) Final model on all data, forecast the next horizon_days.
    future_idx = pd.date_range(s.index.max() + pd.Timedelta(hours=1), periods=horizon_days * 24, freq="h")
    fc = pd.DataFrame({"timestamp": future_idx, "predicted_kwh": _fit_predict(s, future_idx)})
    return dict(
        series=s,
        test=pd.DataFrame({"timestamp": test.index, "actual_kwh": test.values, "predicted_kwh": pred_test}),
        forecast=fc,
        peaks=peak_windows(fc),
        scores=model_scores,
        baseline_scores=base_scores,
        holdout_days=holdout_days,
        horizon_days=horizon_days,
        train_hours=int(len(train)),
    )