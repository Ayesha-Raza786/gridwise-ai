#!/usr/bin/env python3
"""
inspect_bdg2.py - quick look at the BDG2 files you downloaded.

Usage:
    python inspect_bdg2.py <electricity_csv> <metadata_csv>

Example:
    python inspect_bdg2.py raw/bdg2/electricity_cleaned.csv raw/bdg2/metadata.csv

Copy the printed output and send it back so prepare_bdg2.py can be written
to match the real column names.
"""
import sys

import pandas as pd


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    elec_path, meta_path = sys.argv[1], sys.argv[2]

    elec = pd.read_csv(elec_path, nrows=5)
    full_rows = sum(1 for _ in open(elec_path, encoding="utf-8")) - 1
    print("=== ELECTRICITY FILE ===")
    print(f"rows: {full_rows:,} | columns: {elec.shape[1]}")
    print("first 8 columns:", elec.columns.tolist()[:8])
    print(elec.iloc[:3, :5].to_string())

    meta = pd.read_csv(meta_path)
    print("\n=== METADATA FILE ===")
    print(f"rows: {len(meta):,} | columns: {meta.shape[1]}")
    print("columns:", meta.columns.tolist())
    for col in meta.columns:
        if any(k in col.lower() for k in ("primary", "usage", "site")) and meta[col].nunique() < 60:
            print(f"\nvalue counts for '{col}':")
            print(meta[col].value_counts().head(25).to_string())


if __name__ == "__main__":
    main()