
import os
import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/real_bdg2_sample.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

os.makedirs("reports/figures", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Sort records
df = df.sort_values(["building", "timestamp"])

# 1. Dataset information
print("\n--- DATASET INFORMATION ---")
print(df.info())
print("\nPeriod:", df["timestamp"].min(), "to", df["timestamp"].max())
print("\nBuildings:", df["building"].nunique())

# 2. Building-wise statistics
stats = df.groupby("building")["kwh"].agg(
    ["count", "mean", "median", "std", "min", "max"]
)

stats.to_csv("reports/building_statistics.csv")

print("\n--- BUILDING STATISTICS ---")
print(stats)

# 3. Missing timestamp investigation
print("\n--- MISSING TIMESTAMPS ---")

for building, group in df.groupby("building"):
    expected = pd.date_range(
        group["timestamp"].min(),
        group["timestamp"].max(),
        freq="h"
    )

    missing = expected.difference(group["timestamp"])

    print(f"\n{building}: {len(missing)} missing hours")
    print(missing.tolist()[:25])

# 4. Hourly consumption profile
df["hour"] = df["timestamp"].dt.hour

hourly = df.groupby(["building", "hour"])["kwh"].mean().unstack(0)

hourly.plot(figsize=(12, 6))
plt.title("Average Hourly Consumption by Building")
plt.xlabel("Hour of Day")
plt.ylabel("Mean Recorded Value (source unit)")
plt.xticks(range(24))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/hourly_consumption.png")
plt.close()

# 5. Daily average trends
df["date"] = df["timestamp"].dt.date

daily = df.groupby(["date", "building"])["kwh"].mean().unstack()

daily.plot(figsize=(14, 6), alpha=0.8)
plt.title("Daily Average Consumption by Building")
plt.xlabel("Date")
plt.ylabel("Mean Recorded Value (source unit)")
plt.tight_layout()
plt.savefig("reports/figures/daily_trends.png")
plt.close()

# 6. Monthly patterns
df["month"] = df["timestamp"].dt.month

monthly = df.groupby(["month", "building"])["kwh"].mean().unstack()

monthly.plot(kind="bar", figsize=(13, 6))
plt.title("Monthly Average Consumption by Building")
plt.xlabel("Month")
plt.ylabel("Mean Recorded Value (source unit)")
plt.tight_layout()
plt.savefig("reports/figures/monthly_patterns.png")
plt.close()

# 7. Consumption distribution
df.boxplot(
    column="kwh",
    by="building",
    figsize=(13, 6),
    rot=25
)

plt.title("Consumption Distribution by Building")
plt.suptitle("")
plt.ylabel("Recorded Value (source unit)")
plt.tight_layout()
plt.savefig("reports/figures/consumption_distribution.png")
plt.close()

print("\nEDA completed successfully.")
print("Check reports/ and reports/figures/")
