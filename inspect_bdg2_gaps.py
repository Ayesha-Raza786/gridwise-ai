
import pandas as pd

df = pd.read_csv("data/real_bdg2_sample.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

target_time = pd.Timestamp("2017-06-27 06:00:00")

print("\n--- BUILDING READINGS BEFORE MISSING PERIOD ---")

for building in ["Rat_education_Kelsey", "Rat_education_Robyn"]:
    group = df[df["building"] == building].set_index("timestamp")

    print(f"\n{building}")

    print(group.loc[
        "2017-06-27 00:00":"2017-06-27 05:00"
    ])

    print("\nReadings after missing period:")
    print(group.loc[
        "2017-06-28 00:00":"2017-06-28 05:00"
    ])

print("\n--- OTHER BUILDINGS ON MISSING DATE ---")

print(
    df[df["timestamp"].dt.date == target_time.date()]
    .groupby("building")["kwh"]
    .agg(["count", "mean", "min", "max"])
)
