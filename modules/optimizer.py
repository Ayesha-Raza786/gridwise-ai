"""
Module 3: Optimization and Solar / Battery / Backup simulation
Plain, deterministic Python. No machine learning, no LLM.

All prices, costs and efficiencies below are ASSUMPTIONS and are editable in the app.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.monitoring import is_peak

# ---------------------------------------------------------------- load shifting

DEFAULT_TARGET_HOURS = [0, 1, 2, 3, 4, 5]   # early morning: e.g. fill water tanks before the evening peak


def default_heavy_load(df: pd.DataFrame, tariff) -> str:
    """Water pumps if present, otherwise the building with the most energy in peak hours."""
    names = df["building"].unique().tolist()
    pumps = [n for n in names if "pump" in n.lower()]
    if pumps:
        return pumps[0]
    d = df.assign(peak=is_peak(df["timestamp"].dt.hour, tariff))
    return d[d["peak"]].groupby("building")["kwh"].sum().idxmax()


def shift_load(df: pd.DataFrame, building: str, tariff, shift_share: float = 0.8,
               target_hours=None) -> dict:
    """
    Move `shift_share` of the building's energy used in peak hours to off-peak target hours
    of the same day. Saving = moved kWh x (peak rate - off-peak rate).
    """
    target_hours = list(DEFAULT_TARGET_HOURS if target_hours is None else target_hours)
    target_hours = [h for h in target_hours if not is_peak([h], tariff)[0]]
    if not target_hours:
        raise ValueError("No off-peak target hours selected.")
    b = df[df["building"] == building][["timestamp", "kwh"]].copy()
    b["hour"] = b["timestamp"].dt.hour
    b["peak"] = is_peak(b["hour"], tariff)
    b["day"] = b["timestamp"].dt.normalize()

    moved_per_day = (b[b["peak"]].groupby("day")["kwh"].sum() * shift_share)
    after = b["kwh"].copy()
    after[b["peak"]] = b.loc[b["peak"], "kwh"] * (1 - shift_share)
    add = b["day"].map(moved_per_day).fillna(0.0) / len(target_hours)
    after = after + np.where(b["hour"].isin(target_hours), add, 0.0)
    b["after"] = after

    rate_gap = tariff["peak_rate"] - tariff["offpeak_rate"]
    b["month"] = b["timestamp"].dt.to_period("M").astype(str)
    peak_part = b[b["peak"]].groupby("month")["kwh"].sum()
    monthly = pd.DataFrame({"peak_kwh_before": peak_part}).reindex(sorted(b["month"].unique())).fillna(0.0)
    monthly["shifted_kwh"] = monthly["peak_kwh_before"] * shift_share
    monthly = monthly.rename_axis("month").reset_index()
    monthly["saving_rs"] = monthly["shifted_kwh"] * rate_gap
    n_months = max(len(monthly), 1)

    prof = b.groupby("hour")[["kwh", "after"]].mean().rename(columns={"kwh": "before"}).reset_index()
    return dict(
        building=building, shift_share=shift_share, target_hours=target_hours, rate_gap=rate_gap,
        monthly=monthly.round(1), profile=prof,
        total_saving=float(monthly["saving_rs"].sum()),
        avg_monthly_saving=float(monthly["saving_rs"].sum() / n_months),
        total_shifted_kwh=float(monthly["shifted_kwh"].sum()),
    )


# ------------------------------------------------- solar + battery + backup simulation

DEFAULT_ASSUMPTIONS = dict(
    solar_cost_per_kwp=120_000.0,    # Rs per kWp installed  (assumption)
    battery_cost_per_kwh=70_000.0,   # Rs per kWh of storage (assumption)
    generator_cost_per_kwh=75.0,     # Rs per kWh from diesel backup (assumption)
    round_trip_eff=0.90,
)


def align_solar(index: pd.DatetimeIndex, solar: pd.DataFrame) -> tuple[np.ndarray, str]:
    """
    kW per kWp for each load timestamp. Exact timestamp match if available, otherwise the
    solar file's average for the same month and hour. Returns (values, note).
    """
    s = solar.copy()
    s["timestamp"] = pd.to_datetime(s["timestamp"])
    s = s.set_index("timestamp")["solar_kw_per_kwp"]
    exact = s.reindex(index)
    if exact.notna().mean() > 0.95:
        return exact.fillna(0.0).values, "Solar data matches the load timestamps."
    mh = s.groupby([s.index.month, s.index.hour]).mean()
    vals = np.array([mh.get((m, h), np.nan) for m, h in zip(index.month, index.hour)])
    missing = float(np.isnan(vals).mean())
    note = "Solar file covers different dates, so the average for the same month and hour was used."
    if missing > 0:
        note += f" {missing:.0%} of hours fall in months with no solar data (treated as 0 kW)."
    return np.nan_to_num(vals, nan=0.0), note


def _run(load, solar_kwh, peak, outage, tariff, gen_cost, batt_kwh, batt_kw, eff):
    """Hour-by-hour dispatch. Returns totals."""
    n = len(load)
    eff1 = np.sqrt(eff)
    soc = 0.0
    grid = gen = solar_used = 0.0
    cost = 0.0
    for i in range(n):
        l, s = load[i], solar_kwh[i]
        used = min(l, s)
        solar_used += used
        deficit = l - used
        surplus = s - used
        if batt_kwh > 0:
            if surplus > 0:                                   # charge from spare solar
                c = min(surplus, batt_kw, (batt_kwh - soc) / eff1)
                soc += c * eff1
            if deficit > 0 and (peak[i] or outage[i]):        # discharge only when it pays or when grid is out
                d = min(deficit, batt_kw, soc * eff1)
                soc -= d / eff1
                deficit -= d
            if not peak[i] and not outage[i] and soc < batt_kwh - 1e-9:   # cheap grid charging off-peak
                c = min(batt_kw, (batt_kwh - soc) / eff1)
                soc += c * eff1
                grid += c
                cost += c * tariff["offpeak_rate"]
        if outage[i]:
            gen += deficit
            cost += deficit * gen_cost
        else:
            grid += deficit
            cost += deficit * (tariff["peak_rate"] if peak[i] else tariff["offpeak_rate"])
    return dict(grid_kwh=grid, generator_kwh=gen, solar_used_kwh=solar_used, energy_cost=cost)


def simulate(df: pd.DataFrame, solar: pd.DataFrame, tariff, kwp: float, batt_kwh: float, batt_kw: float,
             outage_hours=None, assumptions=None) -> dict:
    """Compare three setups over the data period (generator backup covers any assumed outage hours) (campus total load, hour by hour)."""
    a = {**DEFAULT_ASSUMPTIONS, **(assumptions or {})}
    wide = df.pivot_table(index="timestamp", columns="building", values="kwh", aggfunc="sum")
    wide = wide.interpolate(limit=6, limit_area="inside")
    load_s = wide.sum(axis=1, min_count=wide.shape[1]).dropna()
    idx = load_s.index
    load = load_s.values
    solar_per_kwp, note = align_solar(idx, solar)
    solar_kwh = solar_per_kwp * kwp
    peak = is_peak(idx.hour, tariff)
    outage = np.isin(idx.hour, list(outage_hours or []))

    days = max((idx.max() - idx.min()).days + 1, 1)
    scale_month = 30.4 / days
    scale_year = 365.0 / days

    setups = [
        ("Grid only", 0.0, 0.0),
        ("Grid + solar", kwp, 0.0),
        ("Grid + solar + battery", kwp, batt_kwh),
    ]
    rows = []
    for name, k, bk in setups:
        r = _run(load, solar_per_kwp * k, peak, outage, tariff, a["generator_cost_per_kwh"], bk,
                 batt_kw if bk > 0 else 0.0, a["round_trip_eff"])
        capex = k * a["solar_cost_per_kwp"] + bk * a["battery_cost_per_kwh"]
        rows.append(dict(setup=name, **r, capex=capex))
    res = pd.DataFrame(rows)
    base_cost = res.loc[0, "energy_cost"]
    res["monthly_cost"] = res["energy_cost"] * scale_month
    res["monthly_saving"] = (base_cost - res["energy_cost"]) * scale_month
    annual_saving = (base_cost - res["energy_cost"]) * scale_year
    res["payback_years"] = np.where(annual_saving > 0, res["capex"] / annual_saving.replace(0, np.nan), np.nan)
    res["solar_share_%"] = 100 * res["solar_used_kwh"] / load.sum()
    best = res.iloc[1:].sort_values("monthly_saving", ascending=False).iloc[0]
    return dict(
        table=res.round(1), note=note, days=days, avg_load_kw=float(load.mean()),
        best_setup=str(best["setup"]), best_monthly_saving=float(best["monthly_saving"]),
        solar_total_kwh=float(solar_kwh.sum()), outage_hours=sorted(set(outage_hours or [])),
        assumptions=a,
    )