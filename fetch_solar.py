#!/usr/bin/env python3
"""
fetch_solar.py - download REAL hourly solar PV output for Sahiwal from the EU PVGIS service
and save it in the format GridWise AI reads:  timestamp, solar_kw_per_kwp

What the numbers are
  PVGIS (European Commission Joint Research Centre) calculates the hourly electrical output of a
  1 kWp fixed, south-facing PV system from satellite-based solar radiation data for one past year.
  So the file contains real-weather based PV output for Sahiwal, but for the year you choose
  (default 2020), NOT for the year of your load data. The script relabels that year's hourly values
  to your load data's year (--target-years) so the app can match them hour by hour.
  State this plainly in your README: "PVGIS 2020 hourly PV output, relabelled to 2026".

Usage (PowerShell, from the project folder; needs internet):
    python fetch_solar.py
    python fetch_solar.py --year 2022 --target-years 2026
    python fetch_solar.py --target-years 2016 2017          # for the real BDG2 sample

Output (nothing is overwritten):  data/solar_sahiwal_pvgis.csv
Then replace the placeholder yourself (see the commands printed at the end).

Offline test / saved response:  python fetch_solar.py --input-json saved_pvgis.json

Source: https://re.jrc.ec.europa.eu/api/v5_3/seriescalc  (PVGIS non-interactive API)
Cite PVGIS in your README. Check PVGIS's terms of use on its website.
NOTE: this script was written from PVGIS's API documentation. If PVGIS changes its API it may need
small adjustments; the unit sanity check below stops it from writing wrong numbers.
"""
import argparse
import calendar
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

API_URL = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"
LAT, LON = 30.67, 73.11          # Sahiwal, Punjab
PKT_OFFSET_HOURS = 5             # Pakistan Standard Time = UTC+5 (PVGIS times are UTC)


def fetch(year: int, tilt: float, loss: float) -> dict:
    params = dict(lat=LAT, lon=LON, startyear=year, endyear=year, pvcalculation=1, peakpower=1,
                  loss=loss, angle=tilt, aspect=0, outputformat="json")
    req = urllib.request.Request(API_URL + "?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": "GridWiseAI-student-project"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.load(resp)


def to_local_hourly(payload: dict, year: int) -> pd.DataFrame:
    """PVGIS hourly list -> local-time (PKT) table with kW per kWp, one row per hour of `year`."""
    try:
        rows = payload["outputs"]["hourly"]
        df = pd.DataFrame(rows)[["time", "P"]]
    except (KeyError, TypeError):
        sys.exit("Unexpected PVGIS response format (no outputs.hourly with time and P).")
    t = pd.to_datetime(df["time"], format="%Y%m%d:%H%M")
    df["timestamp"] = t.dt.floor("h") + pd.Timedelta(hours=PKT_OFFSET_HOURS)
    df["solar_kw_per_kwp"] = df["P"].astype(float) / 1000.0        # P is in watts for a 1 kWp system

    peak = float(df["solar_kw_per_kwp"].max())
    if not 0.3 <= peak <= 1.2:                                       # protects against a unit mix-up
        sys.exit(f"Sanity check failed: peak output is {peak:.3f} kW per kWp (expected 0.5 to 1.0). "
                 "The units in the PVGIS reply are not what this script expects; nothing was written.")

    df = df[df["timestamp"].dt.year == year].set_index("timestamp")["solar_kw_per_kwp"]
    full = pd.date_range(f"{year}-01-01 00:00", f"{year}-12-31 23:00", freq="h")
    missing = len(full) - len(df)
    if missing > 6:
        sys.exit(f"{missing} hours are missing from the PVGIS data for {year}. Try a different --year.")
    return df.reindex(full).fillna(0.0).rename_axis("timestamp").reset_index()   # a few night hours at the year edge


def relabel(local: pd.DataFrame, target_year: int) -> pd.DataFrame:
    d = local.copy()
    if not calendar.isleap(target_year):
        d = d[~((d["timestamp"].dt.month == 2) & (d["timestamp"].dt.day == 29))]
    d["timestamp"] = d["timestamp"].apply(lambda t: t.replace(year=target_year))
    return d


def main():
    ap = argparse.ArgumentParser(description="Download real hourly PV output for Sahiwal from PVGIS")
    ap.add_argument("--year", type=int, default=2020, help="PVGIS data year to download (default 2020)")
    ap.add_argument("--target-years", type=int, nargs="+", default=[2026],
                    help="year(s) of your load data; the downloaded year is relabelled to each (default 2026)")
    ap.add_argument("--tilt", type=float, default=30.0, help="panel tilt in degrees (default 30, south-facing)")
    ap.add_argument("--loss", type=float, default=14.0, help="system losses in percent (default 14)")
    ap.add_argument("--input-json", help="use a saved PVGIS JSON response instead of downloading")
    ap.add_argument("--out", default="data/solar_sahiwal_pvgis.csv")
    args = ap.parse_args()

    if args.input_json:
        payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    else:
        print(f"Requesting PVGIS hourly PV output for {LAT}N {LON}E, year {args.year} ...")
        try:
            payload = fetch(args.year, args.tilt, args.loss)
        except Exception as e:
            sys.exit(f"Could not download from PVGIS ({type(e).__name__}: {e}). Check your internet connection "
                     "or try again later. The app keeps working with the placeholder solar file.")

    local = to_local_hourly(payload, args.year)
    out = pd.concat([relabel(local, y) for y in args.target_years], ignore_index=True)
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    out["solar_kw_per_kwp"] = out["solar_kw_per_kwp"].round(4)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)

    yearly = local["solar_kw_per_kwp"].sum()
    print(f"\nSaved {len(out):,} rows to {path}")
    print(f"Peak output {local['solar_kw_per_kwp'].max():.2f} kW per kWp | "
          f"yearly energy {yearly:,.0f} kWh per kWp | capacity factor {yearly / 8760:.1%}")
    print("\nTo use it (PowerShell) - keeps a backup of the placeholder:")
    print("  Rename-Item data\\solar_sahiwal.csv solar_sahiwal_placeholder.csv")
    print(f"  Rename-Item {str(path).replace('/', chr(92))} solar_sahiwal.csv")


if __name__ == "__main__":
    main()