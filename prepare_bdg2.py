#!/usr/bin/env python3
"""
prepare_bdg2.py - convert REAL Building Data Genome Project 2 (BDG2) electricity
data into the GridWise format:  timestamp, building, kwh

What it does
------------
1. Reads the BDG2 metadata and keeps buildings whose primaryspaceusage is "Education".
2. Loads only those buildings' columns from the big wide electricity file.
3. Keeps buildings with good data quality (few gaps, not mostly zero, not tiny).
4. Picks ONE site (same city/weather/time zone) and takes the best N buildings from it.
5. Fills short gaps (up to 6 hours) by linear interpolation; drops anything still missing.
6. Writes a long-format CSV the app can read, plus a table describing the selection.

Usage (from the project folder):
    python prepare_bdg2.py
    python prepare_bdg2.py --n-buildings 6 --site Panther

Outputs:
    data/real_bdg2_sample.csv       timestamp, building, kwh   (REAL data, 2016-2017)
    data/real_bdg2_selection.csv    which buildings were kept and why (use in README)

Data source / citation (put this in your README):
    Miller, C. et al. "The Building Data Genome Project 2, energy meter data from the
    ASHRAE Great Energy Predictor III competition." Scientific Data 7, 368 (2020).
    https://doi.org/10.1038/s41597-020-00712-x
    Check the dataset license on its GitHub/Zenodo page before submitting.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Prepare real BDG2 data for GridWise AI")
    ap.add_argument("--electricity", default="raw/bdg2/electricity_cleaned.csv")
    ap.add_argument("--metadata", default="raw/bdg2/metadata.csv")
    ap.add_argument("--out", default="data")
    ap.add_argument("--usage", default="Education", help="primaryspaceusage to keep")
    ap.add_argument("--n-buildings", type=int, default=6)
    ap.add_argument("--site", default=None, help="force a site, e.g. Panther (default: best site)")
    ap.add_argument("--min-completeness", type=float, default=0.97)
    ap.add_argument("--min-mean-kwh", type=float, default=5.0)
    ap.add_argument("--min-nonzero", type=float, default=0.95)
    ap.add_argument("--max-gap-hours", type=int, default=6)
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata)
    header = pd.read_csv(args.electricity, nrows=0).columns.tolist()

    cand = meta[(meta["primaryspaceusage"] == args.usage) & meta["building_id"].isin(header)]
    if cand.empty:
        sys.exit(f"No '{args.usage}' buildings found in both files. Check the file paths.")
    print(f"{len(cand)} '{args.usage}' buildings have an electricity column.")

    # Load only the columns we need (the full file has ~1,579 columns).
    wide = pd.read_csv(args.electricity, usecols=["timestamp"] + cand["building_id"].tolist(),
                       parse_dates=["timestamp"]).set_index("timestamp")

    stats = pd.DataFrame({
        "completeness": wide.notna().mean(),
        "mean_kwh": wide.mean(),
        "nonzero_share": (wide > 0).sum() / wide.notna().sum().replace(0, float("nan")),
    }).join(cand.set_index("building_id")[["site_id", "sqm"]])

    ok = stats[(stats["completeness"] >= args.min_completeness)
               & (stats["mean_kwh"] >= args.min_mean_kwh)
               & (stats["nonzero_share"] >= args.min_nonzero)]
    if ok.empty:
        sys.exit("No building passed the quality filters. Try lowering --min-completeness.")

    per_site = ok["site_id"].value_counts()
    print("\nBuildings passing quality filters, per site:")
    print(per_site.to_string())

    site = args.site or per_site.index[0]
    if site not in per_site.index:
        sys.exit(f"Site '{site}' has no qualifying buildings.")
    chosen = (ok[ok["site_id"] == site]
              .sort_values(["completeness", "mean_kwh"], ascending=False)
              .head(args.n_buildings))
    if len(chosen) < args.n_buildings:
        print(f"WARNING: only {len(chosen)} qualifying buildings at site {site}.")
    print(f"\nChosen site: {site} -> {len(chosen)} buildings")

    sel = wide[chosen.index]
    missing_before = int(sel.isna().sum().sum())
    sel = sel.interpolate(limit=args.max_gap_hours, limit_area="inside")
    missing_after = int(sel.isna().sum().sum())
    print(f"Missing hourly values: {missing_before} before filling, {missing_after} after "
          f"(gaps up to {args.max_gap_hours} h interpolated; the rest are dropped).")

    long = (sel.reset_index()
               .melt(id_vars="timestamp", var_name="building", value_name="kwh")
               .dropna())
    long["kwh"] = long["kwh"].round(2)
    long = long.sort_values(["timestamp", "building"])
    long["timestamp"] = long["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "real_bdg2_sample.csv", index=False)

    report = chosen.rename_axis("building").reset_index()
    report["completeness"] = report["completeness"].round(4)
    report["mean_kwh"] = report["mean_kwh"].round(1)
    report["nonzero_share"] = report["nonzero_share"].round(4)
    report.to_csv(out / "real_bdg2_selection.csv", index=False)

    print(f"\nWrote {len(long):,} rows to {out / 'real_bdg2_sample.csv'}")
    print(f"Period: {long['timestamp'].min()} to {long['timestamp'].max()}")
    print("\nKept buildings:")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()