"""
30-day campus demand forecast: training, hidden-period test, reports and figures.

Run from the project root (needs scikit-learn and matplotlib):
    python src/forecast_30day.py
    python src/forecast_30day.py data/my_other_file.csv

For each input file (default: the real BDG2 sample and the simulated campus) it writes
    reports/forecast_30day_metrics.csv              errors of the model and the baselines
    reports/forecast_30day_<name>.csv               the 30-day forecast with a likely range
    reports/forecast_30day_backtest_<name>.csv      hidden test days: actual vs model vs baseline
    reports/figures/forecast_30day_<name>.png       forecast and backtest charts

This uses the same code as the dashboard (modules/forecast_ml.py), so the numbers match the app.
The one-hour-ahead models trained in src/ cannot do a 30-day forecast (they need the previous
hour, day and week), which is why this separate direct 30-day model exists.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from modules import forecast_ml as fm  # noqa: E402

REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_FILES = [ROOT / "data" / "real_bdg2_sample.csv", ROOT / "data" / "university_load.csv"]


def run_one(path: Path) -> dict:
    name = path.stem
    print(f"\n========== {name} ==========")
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    r = fm.run_forecast(df)

    s, b, p = r["scores"], r["baseline_scores"], r["profile_scores"]
    print(f"Hidden test period: {r['holdout_days']} days | training rows: {r['train_rows']:,} "
          f"from {r['n_origins']} forecast origins")
    print(f"Correction weight chosen on validation: {r['correction_weight']} (validation MAE: {r['validation_mae']})")
    print(r["selection_note"])
    fcs = r["full_correction_scores"]
    print(f"Model (chosen)   MAE {s['mae']:.2f} kWh/h  RMSE {s['rmse']:.2f}  MAPE {s['mape']:.2f}%")
    print(f"Full correction  MAE {fcs['mae']:.2f} kWh/h  RMSE {fcs['rmse']:.2f}  MAPE {fcs['mape']:.2f}%")
    print(f"Last-4-week prof MAE {p['mae']:.2f} kWh/h  RMSE {p['rmse']:.2f}  MAPE {p['mape']:.2f}%")
    print(f"Average week     MAE {b['mae']:.2f} kWh/h  RMSE {b['rmse']:.2f}  MAPE {b['mape']:.2f}%")
    fc = r["forecast"]
    print(f"Next 30 days: {fc['predicted_kwh'].sum():,.0f} kWh predicted "
          f"({fc['timestamp'].min():%Y-%m-%d} to {fc['timestamp'].max():%Y-%m-%d})")
    if r["importance"] is not None:
        print("\nFeature importance (permutation, on the hidden test days):")
        print(r["importance"].round(4).to_string(index=False))

    fc.to_csv(REPORT_DIR / f"forecast_30day_{name}.csv", index=False)
    r["holdout"].to_csv(REPORT_DIR / f"forecast_30day_backtest_{name}.csv", index=False)

    fig, ax = plt.subplots(2, 1, figsize=(11, 8))
    hist = r["series"].iloc[-24 * 14:]
    ax[0].plot(hist.index, hist.values, label="Actual (last 14 days)", lw=1)
    ax[0].fill_between(fc["timestamp"], fc["lower_kwh"], fc["upper_kwh"], alpha=0.2, label="Likely range (approx. 80%)")
    ax[0].plot(fc["timestamp"], fc["predicted_kwh"], label="Forecast", lw=1)
    ax[0].set_title(f"{name}: forecast for the next 30 days")
    ax[0].set_ylabel("Campus kWh per hour")
    ax[0].legend()
    ho = r["holdout"]
    ax[1].plot(ho["timestamp"], ho["actual_kwh"], label="Actual", lw=1)
    ax[1].plot(ho["timestamp"], ho["predicted_kwh"], label=f"Model (MAPE {s['mape']:.1f}%)", lw=1)
    ax[1].plot(ho["timestamp"], ho["baseline_kwh"], label=f"Average week (MAPE {b['mape']:.1f}%)", lw=1, ls=":")
    ax[1].set_title("Test on hidden days: the model had not seen these")
    ax[1].set_ylabel("Campus kWh per hour")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"forecast_30day_{name}.png", dpi=130)
    plt.close(fig)

    return dict(dataset=name, holdout_days=r["holdout_days"], train_rows=r["train_rows"],
                correction_weight=r["correction_weight"], full_correction_mape=r["full_correction_scores"]["mape"],
                model_mae=s["mae"], model_rmse=s["rmse"], model_mape=s["mape"],
                profile_mae=p["mae"], profile_mape=p["mape"],
                avg_week_mae=b["mae"], avg_week_mape=b["mape"], next30_kwh=float(fc["predicted_kwh"].sum()))


def main():
    files = [Path(a) for a in sys.argv[1:]] or DEFAULT_FILES
    rows = []
    for f in files:
        if not f.exists():
            print(f"Skipping {f}: file not found")
            continue
        rows.append(run_one(f))
    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(REPORT_DIR / "forecast_30day_metrics.csv", index=False)
        print("\n========== SUMMARY ==========")
        print(out.round(2).to_string(index=False))
        print("\nSaved to:", REPORT_DIR)


if __name__ == "__main__":
    main()