#!/usr/bin/env python3
"""
generate_data.py  -  GridWise AI synthetic data generator
=========================================================

Creates three files (default folder: ./data):

  university_load.csv   timestamp, building, kwh      (hourly, one row per building per hour)
  solar_sahiwal.csv     timestamp, solar_kw_per_kwp   (hourly PV output for 1 kWp)
  injected_faults.csv   the "answer key" for evaluating the anomaly detector
  data_card.md          plain-language description of every assumption (put it in your repo)

IMPORTANT - what this data is and is not
----------------------------------------
This is SIMULATED data, produced by a transparent, seeded, rule-based model
(daily/weekly occupancy profiles + temperature-driven cooling/heating + noise).
It is NOT measured meter data and nothing here is "learned" from a hidden source.
Every number comes from the constants in this file, so every number can be
explained and changed. Run with the same --seed and you get identical files.

Use it for: demonstrating the app, and testing anomaly detection against KNOWN faults.
Do NOT use it to claim real campus consumption. Validate forecasting accuracy on real
data (e.g. Building Data Genome Project 2) and replace the solar file with real
NASA POWER / PVGIS data for Sahiwal (same two-column format).

Usage:
    python generate_data.py
    python generate_data.py --seed 7 --start 2026-01-01 --end 2026-06-30 --out data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# 1. Location and calendar assumptions
# --------------------------------------------------------------------------
LAT, LON = 30.67, 73.11          # Sahiwal, Punjab (approx.)
TZ_MERIDIAN = 75.0               # Pakistan Standard Time = UTC+5 -> 75 deg E

# Approximate typical monthly mean air temperature (deg C) for central Punjab.
# These are climate-typical ASSUMPTIONS, not measurements. For stronger
# defensibility, replace with NASA POWER T2M for Sahiwal.
MONTHLY_MEAN_C = [12.5, 15.5, 21.0, 27.5, 32.5, 35.0, 34.0, 33.0, 31.0, 26.0, 19.0, 13.5]
MID_MONTH_DOY = [15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349]

# Public holidays treated like weekends. Approximate (Eid dates depend on moon
# sighting) and easy to edit.
HOLIDAYS = pd.to_datetime([
    "2026-02-05",                                   # Kashmir Day
    "2026-03-21", "2026-03-22", "2026-03-23",       # Eid ul Fitr (approx.) + Pakistan Day
    "2026-05-01",                                   # Labour Day
    "2026-05-27", "2026-05-28", "2026-05-29",       # Eid ul Adha (approx.)
])


def make_profile(spec, default=0.0):
    """Build a 24-value hourly occupancy profile (0 = empty, 1 = fully in use)."""
    arr = np.full(24, default, dtype=float)
    for (a, b), v in spec:
        arr[a:b] = v
    return arr


# --------------------------------------------------------------------------
# 2. Building assumptions (all editable)
#    base = always-on load (kW), peak = load at full use (kW),
#    cool/heat = how strongly weather drives extra load (share of peak-base)
# --------------------------------------------------------------------------
ACADEMIC_WE = make_profile([((10, 15), 0.10)], default=0.03)
PUMP_PROFILE = make_profile(
    [((5, 6), 0.35), ((6, 9), 1.0), ((9, 17), 0.12), ((17, 18), 0.6), ((18, 21), 1.0), ((21, 22), 0.3)],
    default=0.03,
)

BUILDINGS = {
    "Library": dict(
        base=6, peak=55, cool=0.40, heat=0.10,
        wd=make_profile([((0, 8), 0.02), ((8, 9), 0.4), ((9, 10), 0.7), ((10, 20), 0.95),
                         ((20, 21), 0.8), ((21, 22), 0.55), ((22, 23), 0.25), ((23, 24), 0.03)]),
        we=make_profile([((10, 17), 0.6), ((17, 20), 0.4), ((20, 22), 0.25)], default=0.02),
    ),
    "Admin Block": dict(
        base=4, peak=42, cool=0.45, heat=0.15,
        wd=make_profile([((7, 8), 0.3), ((8, 9), 0.75), ((9, 16), 1.0), ((16, 17), 0.7), ((17, 18), 0.25)],
                        default=0.03),
        we=make_profile([], default=0.03),
    ),
    "CS Department": dict(
        base=8, peak=72, cool=0.45, heat=0.10,
        wd=make_profile([((0, 7), 0.03), ((7, 8), 0.25), ((8, 9), 0.6), ((9, 13), 1.0), ((13, 14), 0.85),
                         ((14, 17), 0.95), ((17, 20), 0.4), ((20, 24), 0.05)]),
        we=ACADEMIC_WE,
    ),
    "Engineering Lab": dict(
        base=18, peak=125, cool=0.35, heat=0.05,
        wd=make_profile([((0, 7), 0.10), ((7, 8), 0.3), ((8, 9), 0.6), ((9, 13), 1.0), ((13, 14), 0.9),
                         ((14, 17), 1.0), ((17, 18), 0.5), ((18, 20), 0.25), ((20, 24), 0.10)]),
        we=make_profile([((10, 15), 0.2)], default=0.10),
    ),
    "Hostel A": dict(
        base=12, peak=85, cool=0.40, heat=0.20,
        wd=make_profile([((0, 6), 0.55), ((6, 7), 0.5), ((7, 8), 0.4), ((8, 15), 0.3), ((15, 17), 0.45),
                         ((17, 18), 0.6), ((18, 19), 0.8), ((19, 23), 1.0), ((23, 24), 0.75)]),
        we=make_profile([((0, 6), 0.55), ((6, 8), 0.5), ((8, 17), 0.5), ((17, 18), 0.65), ((18, 19), 0.85),
                         ((19, 23), 1.0), ((23, 24), 0.75)]),
    ),
    "Cafeteria": dict(
        base=5, peak=34, cool=0.15, heat=0.0,
        wd=make_profile([((7, 8), 0.3), ((8, 10), 0.5), ((10, 11), 0.3), ((11, 12), 0.6), ((12, 14), 1.0),
                         ((14, 15), 0.5), ((15, 17), 0.25), ((17, 18), 0.4), ((18, 19), 0.7),
                         ((19, 21), 0.75), ((21, 22), 0.35)], default=0.03),
        we=make_profile([((8, 10), 0.3), ((12, 14), 0.6), ((18, 21), 0.6)], default=0.03),
    ),
    "Auditorium": dict(           # low baseline + random events (see build_building)
        base=2, peak=55, cool=0.50, heat=0.0,
        wd=make_profile([], default=0.03),
        we=make_profile([], default=0.03),
    ),
    "Water Pumps": dict(          # flexible load -> candidate for off-peak shifting (Module 3)
        base=1.5, peak=38, cool=0.0, heat=0.0,
        wd=PUMP_PROFILE,
        we=PUMP_PROFILE,
    ),
}

NO_NIGHT_FAULT = {"Hostel A", "Water Pumps"}                       # naturally active at night
WEEKEND_FAULT_BUILDINGS = ["Library", "CS Department", "Engineering Lab", "Admin Block"]
N_SPIKES, N_NIGHT, N_WEEKEND = 12, 8, 4


# --------------------------------------------------------------------------
# 3. Weather and solar models
# --------------------------------------------------------------------------
def simulate_temperature(index: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Hourly air temperature: seasonal mean + autocorrelated daily anomaly + daily cycle."""
    days = pd.date_range(index[0].normalize(), index[-1].normalize(), freq="D")
    seasonal = np.interp(days.dayofyear, MID_MONTH_DOY, MONTHLY_MEAN_C, period=365)
    anomaly = np.zeros(len(days))
    for i in range(1, len(days)):                      # AR(1): weather persists for a few days
        anomaly[i] = 0.7 * anomaly[i - 1] + rng.normal(0, 1.6)
    daily_mean = seasonal + anomaly
    amp = 3.5 + 0.1 * daily_mean                        # bigger day/night swing in summer
    day_idx = (index.normalize() - days[0]).days.values
    hour = index.hour.values
    return daily_mean[day_idx] + amp[day_idx] * np.sin(2 * np.pi * (hour - 9) / 24)


def simulate_solar(index: pd.DatetimeIndex, temp_c: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    PV output (kW per kWp) from solar geometry + the Haurwitz clear-sky model,
    scaled by a random daily cloudiness and a temperature derate.
    PLACEHOLDER: replace with real NASA POWER / PVGIS data for Sahiwal when possible.
    """
    doy = index.dayofyear.values
    t_clock = index.hour.values + 0.5                              # mid-hour
    b = 2 * np.pi * (doy - 81) / 364
    eot_min = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)   # equation of time
    solar_time = t_clock + (LON - TZ_MERIDIAN) / 15 + eot_min / 60
    hour_angle = np.radians(15 * (solar_time - 12))
    decl = np.radians(23.45 * np.sin(2 * np.pi * (284 + doy) / 365))
    lat = np.radians(LAT)
    sin_elev = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    s = np.clip(sin_elev, 1e-6, None)
    ghi_clear = np.where(sin_elev > 0, 1098 * s * np.exp(-0.057 / s), 0.0)       # W/m2 (Haurwitz)

    days = pd.date_range(index[0].normalize(), index[-1].normalize(), freq="D")
    month = days.month.values
    p_cloudy = np.where(np.isin(month, [12, 1, 2]), 0.40, np.where(np.isin(month, [7, 8]), 0.55, 0.22))
    cloudy = rng.random(len(days)) < p_cloudy
    k_day = np.where(cloudy, rng.uniform(0.35, 0.85, len(days)), rng.uniform(0.90, 1.0, len(days)))
    day_idx = (index.normalize() - days[0]).days.values
    k = k_day[day_idx] * rng.uniform(0.95, 1.05, len(index))
    ghi = ghi_clear * np.clip(k, 0, 1.05)

    t_cell = temp_c + 0.025 * ghi
    derate = 1 - 0.004 * np.clip(t_cell - 25, 0, None)               # ~0.4 %/deg C above 25 C
    return np.clip(ghi / 1000 * 0.80 * derate, 0, 1)                 # 0.80 = performance ratio


# --------------------------------------------------------------------------
# 4. Load model
# --------------------------------------------------------------------------
def build_building(name, cfg, index, off_day, temp_c, rng) -> np.ndarray:
    hour = index.hour.values
    occ = np.where(off_day, cfg["we"][hour], cfg["wd"][hour]).astype(float)

    if name == "Auditorium":                       # random events on ~12 % of days
        day_idx = (index.normalize() - index[0].normalize()).days.values
        for d in range(day_idx.max() + 1):
            if rng.random() < 0.12:
                start = int(rng.choice([10, 14, 18]))
                dur = int(rng.integers(2, 5))
                m = (day_idx == d) & (hour >= start) & (hour < start + dur)
                occ[m] = np.maximum(occ[m], rng.uniform(0.7, 1.0))

    span = cfg["peak"] - cfg["base"]
    kw = cfg["base"] + span * occ
    cool = np.clip((temp_c - 24) / 12, 0, 1.5)     # extra load when hot
    heat = np.clip((14 - temp_c) / 10, 0, 1.5)     # extra load when cold
    kw = kw + span * (cfg["cool"] * cool + cfg["heat"] * heat) * (0.35 + 0.65 * occ)

    e = np.zeros(len(kw))                          # autocorrelated multiplicative noise (~4 %)
    eps = rng.normal(0, 0.035, len(kw))
    for t in range(1, len(kw)):
        e[t] = 0.6 * e[t - 1] + eps[t]
    return kw * np.exp(e)                          # 1 h at X kW = X kWh


# --------------------------------------------------------------------------
# 5. Fault injection (the "answer key")
# --------------------------------------------------------------------------
def inject_faults(loads, index, off_day, rng):
    hour = index.hour.values
    date = index.normalize()
    days = pd.DatetimeIndex(date.unique())
    day_off = {d: bool(o) for d, o in zip(days, [off_day[date == d][0] for d in days])}
    work_days = [d for d in days if not day_off[d]]
    saturdays = [d for d in days if d.weekday() == 5 and d not in HOLIDAYS]
    names = list(BUILDINGS)
    used, faults = set(), []

    def record(kind, b, mask, note):
        faults.append(dict(
            fault_id=f"F{len(faults) + 1:02d}", fault_type=kind, building=b,
            start=index[mask][0].strftime("%Y-%m-%d %H:%M"),
            end=index[mask][-1].strftime("%Y-%m-%d %H:%M"),
            n_hours=int(mask.sum()), description=note))

    def place(count, kind, pool_buildings, pool_days, apply):
        placed, attempts = 0, 0
        while placed < count and attempts < 500 and pool_days:
            attempts += 1
            b = str(rng.choice(pool_buildings))
            d = pool_days[int(rng.integers(len(pool_days)))]
            if (b, d) in used:
                continue
            used.add((b, d))
            apply(b, d)
            placed += 1

    def spike(b, d):
        start, dur = int(rng.integers(9, 16)), int(rng.integers(2, 5))
        mask = (date == d) & (hour >= start) & (hour < start + dur)
        mult = rng.uniform(2.2, 3.5)
        loads[b][mask] *= mult
        record("spike", b, mask, f"load multiplied by {mult:.2f} for {dur} h during working hours")

    def night(b, d):
        mask = (date == d) & (hour <= 5)
        cfg = BUILDINGS[b]
        extra = rng.uniform(0.45, 0.70) * (cfg["peak"] - cfg["base"])
        loads[b][mask] += extra * rng.uniform(0.95, 1.05, mask.sum())
        record("night_wastage", b, mask, f"+{extra:.0f} kW left on between 00:00 and 05:59")

    def weekend(b, d):
        mask = (date == d) & (hour >= 9) & (hour <= 16)
        cfg = BUILDINGS[b]
        frac = rng.uniform(0.50, 0.75)
        loads[b][mask] += frac * (cfg["peak"] - cfg["base"]) * cfg["wd"][hour[mask]]
        record("weekend_wastage", b, mask, f"building run at ~{frac:.0%} of a weekday on a Saturday")

    place(N_SPIKES, "spike", names, work_days, spike)
    place(N_NIGHT, "night_wastage", [n for n in names if n not in NO_NIGHT_FAULT], list(days), night)
    place(N_WEEKEND, "weekend_wastage", WEEKEND_FAULT_BUILDINGS, saturdays, weekend)
    return pd.DataFrame(faults).sort_values("start").reset_index(drop=True)


# --------------------------------------------------------------------------
# 6. Data card + sanity report
# --------------------------------------------------------------------------
def write_data_card(path: Path, args, n_rows: int, n_faults: int):
    rows = "\n".join(f"| {n} | {c['base']} | {c['peak']} |" for n, c in BUILDINGS.items())
    path.write_text(f"""# Data card: GridWise AI synthetic campus data

**Status: SIMULATED. Not measured meter data.**

- Period: {args.start} to {args.end}, hourly. Rows in `university_load.csv`: {n_rows:,}.
- Generated by `generate_data.py` with seed `{args.seed}` (re-running gives identical files).
- Location assumption: Sahiwal, Punjab ({LAT} N, {LON} E), timezone PKT (UTC+5).

## How the load is built
For every building and hour:
`kWh = base + (peak - base) x occupancy(hour, weekday/weekend)`
`      + weather term (extra cooling when hot, heating when cold)`
`      x small autocorrelated noise (about 4 %)`.

- Occupancy profiles encode typical patterns (classes 08:00-17:00, library until 22:00,
  hostel evening peak, cafeteria meal peaks, pumps in morning/evening blocks, random auditorium events).
- Saturdays, Sundays and listed public holidays use the weekend profile.
- Temperature is simulated from typical monthly means for central Punjab plus random day-to-day variation.

## Assumed building sizes (kW)
| Building | Base | Peak |
|---|---|---|
{rows}

These sizes are plausible but invented. They are **assumptions**, not measurements.

## Injected faults (answer key)
`injected_faults.csv` lists {n_faults} known faults (spikes, night-time wastage, weekend wastage).
They exist so detector performance can be measured honestly (caught / missed / false alarms).
The app must **not** read this file when detecting anomalies; only the evaluation code does.

## Solar
`solar_sahiwal.csv` is a physics-based placeholder (solar geometry + Haurwitz clear-sky model +
random cloud days). Replace it with real NASA POWER or PVGIS hourly data for Sahiwal for final results.

## Limits
- Absolute kWh values are not real campus values.
- No load-shedding/outages, exam-season, Ramadan schedule or equipment failures are modelled.
- Forecast accuracy on this data only shows the pipeline works. Report accuracy on real data separately.
- Tariffs are not part of this file; they are editable assumptions in the app.
""", encoding="utf-8")


def sanity_report(df: pd.DataFrame, faults: pd.DataFrame):
    ts = pd.to_datetime(df["timestamp"])
    campus = df.assign(ts=ts).groupby("ts")["kwh"].sum()
    off = (campus.index.weekday >= 5) | campus.index.normalize().isin(HOLIDAYS)
    daily = df.assign(ts=ts).groupby([ts.dt.date, "building"])["kwh"].sum().groupby("building").mean()
    print("\n=== Sanity report ===")
    print(f"rows: {len(df):,} | buildings: {df['building'].nunique()} | "
          f"{ts.min():%Y-%m-%d} to {ts.max():%Y-%m-%d}")
    print(f"missing values: {int(df.isna().sum().sum())} | min kWh: {df['kwh'].min():.2f}")
    print("\naverage daily kWh per building:")
    print(daily.round(0).astype(int).to_string())
    print(f"\ncampus load, working day vs off day: {campus[~off].mean():.0f} kW vs {campus[off].mean():.0f} kW "
          f"(ratio {campus[~off].mean() / campus[off].mean():.2f})")
    print(f"campus peak hour of day (average): {campus.groupby(campus.index.hour).mean().idxmax()}:00")
    print(f"injected faults: {faults['fault_type'].value_counts().to_dict()}")


# --------------------------------------------------------------------------
# 7. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Generate GridWise AI synthetic data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    index = pd.date_range(f"{args.start} 00:00", f"{args.end} 23:00", freq="h")
    off_day = (index.weekday >= 5) | index.normalize().isin(HOLIDAYS)
    temp_c = simulate_temperature(index, rng)

    loads = {n: build_building(n, c, index, off_day, temp_c, rng) for n, c in BUILDINGS.items()}
    faults = inject_faults(loads, index, off_day, rng)

    stamp = index.strftime("%Y-%m-%d %H:%M")
    df = pd.concat([pd.DataFrame({"timestamp": stamp, "building": n, "kwh": np.round(v, 2)})
                    for n, v in loads.items()])
    df = df.sort_values(["timestamp", "building"]).reset_index(drop=True)
    df.to_csv(out / "university_load.csv", index=False)

    solar = pd.DataFrame({"timestamp": stamp,
                          "solar_kw_per_kwp": np.round(simulate_solar(index, temp_c, rng), 4)})
    solar.to_csv(out / "solar_sahiwal.csv", index=False)
    faults.to_csv(out / "injected_faults.csv", index=False)
    write_data_card(out / "data_card.md", args, len(df), len(faults))

    sanity_report(df, faults)
    print(f"\nWrote 4 files to {out.resolve()}")


if __name__ == "__main__":
    main()
