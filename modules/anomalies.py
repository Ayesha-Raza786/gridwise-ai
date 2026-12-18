"""
Module 2b: Anomaly and wastage detection
Statistical rules (robust z-score against each building's normal weekday/hour profile)
confirmed by an Isolation Forest. Only unusually HIGH consumption is flagged.

The detector never sees injected_faults.csv. That file is only used by evaluate().
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

DEFAULT_Z = 5.0          # how many robust standard deviations above normal
DEFAULT_RATIO = 1.8      # and at least this many times the normal value
MIN_EXPECTED_KWH = 0.5   # avoids huge ratios on near-zero loads


def _season_factor(d: pd.DataFrame) -> pd.Series:
    """
    Slow seasonal drift per building (e.g. hotter months need more cooling).
    Level = rolling median of weekday daily means; factor = level / overall median level.
    """
    out = pd.Series(1.0, index=d.index)
    day = d["timestamp"].dt.normalize()
    for b, idx in d.groupby("building").groups.items():
        daily = d.loc[idx].groupby(day.loc[idx])["kwh"].mean()
        wk = daily[daily.index.dayofweek < 5]
        if len(wk) < 10:
            continue
        lvl = wk.rolling(15, center=True, min_periods=5).median()
        lvl = lvl.reindex(daily.index).interpolate(limit_direction="both")
        base = lvl.median()
        if base and base > 0:
            fac = (lvl / base).clip(0.5, 2.0)
            out.loc[idx] = day.loc[idx].map(fac).fillna(1.0).values
    return out


def _expected_profile(d: pd.DataFrame) -> pd.DataFrame:
    """Normal kWh and spread for each building / weekday / hour, adjusted for seasonal drift."""
    fac = _season_factor(d)
    d["adj_kwh"] = d["kwh"] / fac                       # remove slow seasonal drift first
    g = d.groupby(["building", "dow", "hour"])["adj_kwh"]
    med = g.transform("median")
    mad = (d["adj_kwh"] - med).abs().groupby([d["building"], d["dow"], d["hour"]]).transform("median")
    d["expected"] = med * fac
    scale = np.maximum.reduce([1.4826 * mad, 0.05 * med, np.full(len(d), 1e-3)]) * fac
    d["z"] = (d["kwh"] - d["expected"]) / scale
    d["ratio"] = d["kwh"] / np.maximum(d["expected"], MIN_EXPECTED_KWH)
    return d


def detect(df: pd.DataFrame, z_thresh: float = DEFAULT_Z, min_ratio: float = DEFAULT_RATIO):
    """Returns (hourly_flags, events). hourly_flags has one row per building-hour with a 'flag' column."""
    d = df[["timestamp", "building", "kwh"]].copy()
    d["hour"] = d["timestamp"].dt.hour
    d["dow"] = d["timestamp"].dt.dayofweek
    d = _expected_profile(d)

    rule = (d["z"] > z_thresh) & (d["ratio"] > min_ratio)

    # Isolation Forest per building on how unusual each hour looks (confirmation step).
    d["iso_flag"] = False
    for b, idx in d.groupby("building").groups.items():
        sub = d.loc[idx, ["z", "ratio", "hour", "dow", "kwh"]]
        if len(sub) < 200:
            continue
        iso = IsolationForest(n_estimators=150, contamination=0.02, random_state=42)
        d.loc[idx, "iso_flag"] = iso.fit_predict(sub) == -1

    d["flag"] = rule & d["iso_flag"]
    d["excess_kwh"] = np.where(d["flag"], d["kwh"] - d["expected"], 0.0)
    return d, _events(d)


def _events(d: pd.DataFrame) -> pd.DataFrame:
    cols = ["building", "start", "end", "n_hours", "type", "peak_ratio", "excess_kwh"]
    flagged = d[d["flag"]].sort_values(["building", "timestamp"])
    if flagged.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for b, g in flagged.groupby("building"):
        gap = g["timestamp"].diff() > pd.Timedelta(hours=1)
        for _, e in g.groupby(gap.cumsum()):
            n = len(e)
            night_share = float((e["hour"] <= 5).mean())
            if night_share >= 0.8 and n >= 3:
                kind = "night-time wastage"
            elif n >= 4 and (e["dow"] >= 5).all():
                kind = "weekend wastage"
            else:
                kind = "spike"
            rows.append(dict(
                building=b, start=e["timestamp"].min(), end=e["timestamp"].max(), n_hours=n, type=kind,
                peak_ratio=round(float(e["ratio"].max()), 1), excess_kwh=round(float(e["excess_kwh"].sum()), 1),
            ))
    out = pd.DataFrame(rows).sort_values("excess_kwh", ascending=False).reset_index(drop=True)
    return out[cols]


def evaluate(events: pd.DataFrame, faults: pd.DataFrame) -> dict:
    """Compare detected events with the known injected faults (simulated data only)."""
    f = faults.copy()
    f["start"], f["end"] = pd.to_datetime(f["start"]), pd.to_datetime(f["end"])
    ev = events.copy()
    detected = []
    for _, r in f.iterrows():
        hit = ev[(ev["building"] == r["building"]) & (ev["start"] <= r["end"]) & (ev["end"] >= r["start"])]
        detected.append(len(hit) > 0)
    f["detected"] = detected

    false_alarms, fa_by_building = 0, {}
    for _, e in ev.iterrows():
        hit = f[(f["building"] == e["building"]) & (f["start"] <= e["end"]) & (f["end"] >= e["start"])]
        if hit.empty:
            false_alarms += 1
            fa_by_building[e["building"]] = fa_by_building.get(e["building"], 0) + 1

    by_type = f.groupby("fault_type")["detected"].agg(["sum", "count"]).rename(
        columns={"sum": "caught", "count": "injected"}).reset_index()
    caught = int(f["detected"].sum())
    return dict(
        injected=len(f), caught=caught, missed=len(f) - caught,
        recall=caught / len(f) if len(f) else float("nan"),
        events_total=len(ev), false_alarms=false_alarms, false_alarms_by_building=fa_by_building,
        precision=(len(ev) - false_alarms) / len(ev) if len(ev) else float("nan"),
        by_type=by_type,
        missed_faults=f.loc[~f["detected"], ["fault_id", "fault_type", "building", "start", "end"]],
    )