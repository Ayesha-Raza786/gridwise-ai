
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "real_bdg2_sample.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Chronological split boundaries
TRAIN_END = pd.Timestamp("2016-12-31 23:00:00")
VALIDATION_END = pd.Timestamp("2017-06-30 23:00:00")


def add_features(series, building=None):
    """Create leakage-safe features for one hourly time series."""

    df = pd.DataFrame({"target_kwh": series})

    # Calendar features
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    # Historical consumption features.
    # All consumption features use previous hours only.
    df["lag_1"] = df["target_kwh"].shift(1)
    df["lag_24"] = df["target_kwh"].shift(24)
    df["lag_168"] = df["target_kwh"].shift(168)

    df["rolling_mean_24"] = (
        df["target_kwh"].shift(1).rolling(window=24).mean()
    )

    df["timestamp"] = df.index

    if building is not None:
        df["building"] = building

    # Remove rows where target or historical features are unavailable.
    feature_columns = [
        "hour", "day_of_week", "month", "is_weekend",
        "lag_1", "lag_24", "lag_168", "rolling_mean_24"
    ]

    df = df.dropna(subset=["target_kwh"] + feature_columns)

    # Chronological labels: no random splitting.
    df["split"] = np.select(
        [
            df["timestamp"] <= TRAIN_END,
            df["timestamp"] <= VALIDATION_END
        ],
        ["train", "validation"],
        default="test"
    )

    return df.reset_index(drop=True)


def main():
    print("\n========== FEATURE ENGINEERING ==========\n")

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    raw = pd.read_csv(DATA_FILE)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw["kwh"] = pd.to_numeric(raw["kwh"], errors="raise")

    # Build a continuous hourly timeline.
    full_index = pd.date_range(
        start=raw["timestamp"].min(),
        end=raw["timestamp"].max(),
        freq="h"
    )

    individual_results = []

    # 1. Individual building features
    for building, group in raw.groupby("building"):

        series = (
            group.set_index("timestamp")["kwh"]
            .reindex(full_index)
        )

        features = add_features(series, building=building)
        individual_results.append(features)

        print(
            f"{building}: "
            f"{len(features)} usable forecasting rows"
        )

    individual_df = pd.concat(
        individual_results,
        ignore_index=True
    )

    individual_path = (
        ROOT / "data" / "individual_forecasting_features.csv"
    )
    individual_df.to_csv(individual_path, index=False)

    # 2. Total campus consumption.
    # min_count=6 ensures that a total is calculated only
    # when all six buildings have a reading for that hour.
    total_series = (
        raw.pivot(
            index="timestamp",
            columns="building",
            values="kwh"
        )
        .reindex(full_index)
        .sum(axis=1, min_count=6)
    )

    total_features = add_features(total_series)

    total_path = ROOT / "data" / "total_forecasting_features.csv"
    total_features.to_csv(total_path, index=False)

    # 3. Report split sizes
    print("\n--- Individual Forecasting Split ---")
    print(
        individual_df.groupby(["building", "split"])
        .size()
        .unstack(fill_value=0)
    )

    print("\n--- Total Forecasting Split ---")
    print(total_features["split"].value_counts())

    print("\n--- Output Files ---")
    print(individual_path)
    print(total_path)

    print("\nFeature engineering completed successfully.")


if __name__ == "__main__":
    main()
