
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "data" / "real_bdg2_sample.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def validate_dataset():
    print("\n========== BDG2 DATA VALIDATION ==========\n")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    # 1. Basic structure
    required_columns = {"timestamp", "building", "kwh"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Missing columns: {required_columns - set(df.columns)}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )
    df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")

    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Buildings:", sorted(df["building"].dropna().unique()))
    print("Date range:", df["timestamp"].min(), "to", df["timestamp"].max())

    # 2. Data quality checks
    print("\n--- Data Quality ---")
    print("Missing values:\n", df.isnull().sum())
    print("Duplicate records:", df.duplicated().sum())
    print(
        "Duplicate timestamp-building pairs:",
        df.duplicated(["timestamp", "building"]).sum()
    )
    print("Negative consumption:", (df["kwh"] < 0).sum())

    if df[["timestamp", "building", "kwh"]].isnull().any().any():
        raise ValueError("Null values detected. Investigate before training.")

    if (df["kwh"] < 0).any():
        raise ValueError("Negative electricity readings detected.")

    if df.duplicated(["timestamp", "building"]).any():
        raise ValueError("Duplicate timestamp-building records detected.")

    # 3. Building-level statistics
    building_stats = (
        df.groupby("building")["kwh"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
    )

    building_stats.to_csv(
        REPORT_DIR / "building_validation.csv",
        index=False
    )

    print("\n--- Building Statistics ---")
    print(building_stats.to_string(index=False))

    # 4. Detect missing hourly timestamps
    missing_records = []

    for building in sorted(df["building"].unique()):
        building_df = df[df["building"] == building].sort_values("timestamp")

        expected = pd.date_range(
            start=building_df["timestamp"].min(),
            end=building_df["timestamp"].max(),
            freq="h"
        )

        actual = pd.DatetimeIndex(building_df["timestamp"].unique())
        missing = expected.difference(actual)

        for timestamp in missing:
            missing_records.append({
                "building": building,
                "missing_timestamp": timestamp
            })

    missing_df = pd.DataFrame(
        missing_records,
        columns=["building", "missing_timestamp"]
    )

    missing_df.to_csv(
        REPORT_DIR / "missing_timestamps.csv",
        index=False
    )

    print("\n--- Missing Hourly Timestamps ---")
    print("Total missing timestamps:", len(missing_df))

    if not missing_df.empty:
        print(missing_df.groupby("building").size())

    # 5. Create valid total consumption data
    # Only sum timestamps where ALL buildings have readings.
    building_count = df["building"].nunique()

    total_df = (
        df.groupby("timestamp")
        .agg(
            total_kwh=("kwh", "sum"),
            buildings_present=("building", "nunique")
        )
        .reset_index()
    )

    total_df = total_df[
        total_df["buildings_present"] == building_count
    ].copy()

    total_df = total_df.drop(columns="buildings_present")

    total_df.to_csv(
        REPORT_DIR / "total_campus_consumption.csv",
        index=False
    )

    print("\n--- Total Consumption Dataset ---")
    print("Complete hourly records:", len(total_df))
    print("Excluded incomplete timestamps:",
          df["timestamp"].nunique() - len(total_df))

    # 6. Save validation summary
    summary = {
        "total_rows": len(df),
        "number_of_buildings": building_count,
        "start_date": df["timestamp"].min(),
        "end_date": df["timestamp"].max(),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_records": int(df.duplicated().sum()),
        "negative_readings": int((df["kwh"] < 0).sum()),
        "missing_hourly_timestamps": len(missing_df),
        "complete_total_hourly_records": len(total_df)
    }

    pd.DataFrame([summary]).to_csv(
        REPORT_DIR / "data_validation_summary.csv",
        index=False
    )

    print("\nValidation completed successfully.")
    print("Reports saved in:", REPORT_DIR)


if __name__ == "__main__":
    validate_dataset()
