"""
Module 1: Smart Energy Monitoring
Hourly / daily / monthly consumption, building comparison and estimated cost.

Data contract used by every module:
    DataFrame with columns  timestamp (datetime), building (str), kwh (float)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px

# ASSUMPTIONS (Rs per kWh and peak hours). Editable in the app; NOT verified official tariffs.
DEFAULT_TARIFF = dict(peak_rate=58.0, offpeak_rate=42.0, peak_start=18, peak_end=22)

REQUIRED_COLUMNS = ["timestamp", "building", "kwh"]


def load_load_csv(src):
    """Read and validate a load CSV. Returns (DataFrame, number_of_dropped_rows)."""
    df = pd.read_csv(src)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing column(s): {', '.join(missing)}. The file needs: timestamp, building, kwh "
            f"(one row per building per hour)."
        )
    df = df[REQUIRED_COLUMNS].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")
    df["building"] = df["building"].astype(str).str.strip()
    bad = int(df[["timestamp", "kwh"]].isna().any(axis=1).sum())
    df = df.dropna(subset=["timestamp", "kwh"])
    if df.empty:
        raise ValueError("No valid rows found after reading the file.")
    df = df.sort_values(["timestamp", "building"]).reset_index(drop=True)
    return df, bad


def is_peak(hours, tariff) -> np.ndarray:
    """True where the hour of day falls inside the (assumed) peak window."""
    h = np.asarray(hours)
    s, e = int(tariff["peak_start"]), int(tariff["peak_end"])
    return (h >= s) & (h < e) if s < e else (h >= s) | (h < e)


def add_cost(df: pd.DataFrame, tariff) -> pd.DataFrame:
    out = df.copy()
    out["hour"] = out["timestamp"].dt.hour
    out["is_peak"] = is_peak(out["hour"], tariff)
    out["rate"] = np.where(out["is_peak"], tariff["peak_rate"], tariff["offpeak_rate"])
    out["cost"] = out["kwh"] * out["rate"]
    return out


def kpis(df_cost: pd.DataFrame) -> dict:
    total_kwh = float(df_cost["kwh"].sum())
    days = max((df_cost["timestamp"].max() - df_cost["timestamp"].min()).days + 1, 1)
    campus_by_hour = df_cost.groupby("hour")["kwh"].mean()
    return dict(
        total_kwh=total_kwh,
        total_cost=float(df_cost["cost"].sum()),
        peak_share=float(df_cost.loc[df_cost["is_peak"], "kwh"].sum() / total_kwh) if total_kwh else 0.0,
        avg_daily_kwh=total_kwh / days,
        busiest_hour=int(campus_by_hour.idxmax()),
        days=days,
        n_buildings=int(df_cost["building"].nunique()),
        start=str(df_cost["timestamp"].min()),
        end=str(df_cost["timestamp"].max()),
    )


def building_table(df_cost: pd.DataFrame) -> pd.DataFrame:
    g = df_cost.groupby("building")
    t = pd.DataFrame({
        "total_kwh": g["kwh"].sum(),
        "total_cost": g["cost"].sum(),
        "peak_kwh": df_cost[df_cost["is_peak"]].groupby("building")["kwh"].sum(),
    }).fillna(0.0)
    t["share_of_total_%"] = 100 * t["total_kwh"] / t["total_kwh"].sum()
    t["peak_share_%"] = 100 * t["peak_kwh"] / t["total_kwh"].replace(0, np.nan)
    return t.sort_values("total_kwh", ascending=False).round(1).reset_index()


def resample(df: pd.DataFrame, resolution: str) -> pd.DataFrame:
    """Aggregate to Hourly / Daily / Monthly totals per building."""
    if resolution == "Hourly":
        return df[["timestamp", "building", "kwh"]]
    freq = {"Daily": "D", "Monthly": "MS"}[resolution]
    return (df.set_index("timestamp").groupby("building")["kwh"]
              .resample(freq).sum().reset_index())


def fig_consumption(df: pd.DataFrame, resolution: str):
    d = resample(df, resolution)
    if resolution == "Monthly":
        fig = px.bar(d, x="timestamp", y="kwh", color="building", barmode="stack")
    else:
        fig = px.line(d, x="timestamp", y="kwh", color="building")
    fig.update_layout(yaxis_title="kWh", xaxis_title=None, legend_title=None,
                      margin=dict(l=10, r=10, t=30, b=10), height=420)
    return fig


def fig_building_comparison(tbl: pd.DataFrame):
    fig = px.bar(tbl, x="building", y="total_kwh", text=tbl["total_cost"].map(lambda v: f"Rs {v:,.0f}"))
    fig.update_layout(yaxis_title="Total kWh", xaxis_title=None,
                      margin=dict(l=10, r=10, t=30, b=10), height=380)
    fig.update_traces(textposition="outside")
    return fig


def fig_hourly_profile(df: pd.DataFrame):
    d = df.copy()
    d["hour"] = d["timestamp"].dt.hour
    d["day type"] = np.where(d["timestamp"].dt.dayofweek >= 5, "Weekend", "Weekday")
    prof = (d.groupby(["timestamp", "hour", "day type"])["kwh"].sum().reset_index()
              .groupby(["hour", "day type"])["kwh"].mean().reset_index())
    fig = px.line(prof, x="hour", y="kwh", color="day type", markers=True)
    fig.update_layout(yaxis_title="Average campus kWh per hour", xaxis_title="Hour of day",
                      margin=dict(l=10, r=10, t=30, b=10), height=380, legend_title=None)
    return fig


def fig_cost_split(df_cost: pd.DataFrame):
    d = df_cost.assign(period=np.where(df_cost["is_peak"], "Peak", "Off-peak"))
    d = d.groupby(["building", "period"])["cost"].sum().reset_index()
    fig = px.bar(d, x="building", y="cost", color="period", barmode="stack")
    fig.update_layout(yaxis_title="Estimated cost (Rs)", xaxis_title=None, legend_title=None,
                      margin=dict(l=10, r=10, t=30, b=10), height=380)
    return fig