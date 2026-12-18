# GridWise AI

A Streamlit app where a university (or any building owner) uploads hourly electricity records and gets:

1. **Monitoring**: hourly, daily and monthly consumption, building comparison and estimated cost (peak vs off-peak).
2. **Forecasting and anomaly detection**: a 30-day demand forecast with peak windows, plus alerts for spikes and night-time or weekend wastage.
3. **Optimization**: load shifting to off-peak hours, and an hour-by-hour solar + battery + backup-generator comparison.
4. **AI assistant**: plain-language questions and a one-click energy audit report.

**Live app:** _(add your Streamlit Community Cloud link here)_

## Input format

One CSV, one row per building per hour:

| Column | Example |
|---|---|
| `timestamp` | 2026-03-14 19:00 |
| `building` | Library |
| `kwh` | 42.5 |

Upload your own file in the sidebar, or use the demo datasets in `data/`.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

Optional AI writer: set `ANTHROPIC_API_KEY` (environment variable, or `.streamlit/secrets.toml`; this file is git-ignored).
Without a key the app still works and uses built-in templates for the report and answers.

## How reliability is handled

- **Every number is computed in code.** The AI only receives finished results and writes the wording. If the API fails, a template report is shown instead.
- **Forecast accuracy** is measured on a held-out final period that the model never saw during training, and compared with a simple average-week baseline.
- **Anomaly detection** is scored against faults injected at known times into the simulated data. The detector never reads the fault list.
- **Optimization and solar simulation** are plain deterministic Python (no machine learning).
- The demo runs on files saved in this repo and never depends on a live data source.

## Data

| File | What it is |
|---|---|
| `data/university_load.csv` | **Simulated** campus, 8 buildings, hourly, Jan to Jun 2026. Produced by `generate_data.py` (seeded, reproducible). Not measured consumption. |
| `data/injected_faults.csv` | Answer key: 24 known faults (spikes, night-time wastage, weekend wastage) used only to score the detector. |
| `data/solar_sahiwal.csv` | **Placeholder** solar output per kWp (solar geometry + clear-sky model + random cloudy days). Replace with NASA POWER or PVGIS data for final results. |
| `data/real_bdg2_sample.csv` | **Real** hourly electricity of 6 education buildings, 2016 to 2017, from the Building Data Genome Project 2, prepared by `prepare_bdg2.py`. |
| `data/data_card.md` | Every assumption of the simulated data in plain language. |

Citation for the real data: Miller, C. et al. "The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition." *Scientific Data* 7, 368 (2020). Check the dataset's license on its GitHub or Zenodo page.

## Results

Measured by this code. Re-run the app to reproduce.

| Test | Data | Result |
|---|---|---|
| Forecast, last 30 days held out | Simulated campus | MAE 28.5 kWh/h, MAPE 9.5% (average-week baseline: MAPE 20.0%) |
| Forecast, last 30 days held out | Real BDG2 buildings | _(fill in from the app's Forecast page)_ |
| Anomaly detection | Simulated campus, 24 injected faults | 24 of 24 caught, 0 missed |
| False alarms | Simulated campus | 19 of 43 flagged events were not injected faults; all 19 were in the Auditorium, whose random scheduled events are genuinely unusual for that hour (they are not faults) |

Anomaly results hold for this simulated data and these thresholds. Real buildings have no answer key, so no detection score is claimed for them.

## Assumptions to know about

- **Tariffs** (peak Rs 58, off-peak Rs 42, peak 18:00 to 22:00) are placeholders, editable in the app. They are not verified official rates.
- **Solar and battery costs, battery efficiency, generator cost** are assumptions, editable in the app. Payback figures are only as good as these inputs.
- Simulated building sizes are plausible but invented.
- The solar file is a placeholder until replaced by real data.
- The forecast uses calendar patterns plus a recent-level estimate. It does not use weather.

## Out of scope (future work)

User accounts, real meter hardware, live IoT feeds, mobile app, multi-language support, verified tariff compliance, weather-driven forecasting, load-shedding schedules.

## Project structure

```
app.py                  Streamlit entry point
generate_data.py        creates the simulated campus data
prepare_bdg2.py         converts real BDG2 data to the app format
inspect_bdg2.py         helper to inspect the BDG2 download
modules/
  monitoring.py         charts and cost
  forecasting.py        demand forecast and error metrics
  anomalies.py          spike and wastage detection
  optimizer.py          load shifting, solar + battery simulation
  assistant.py          AI report and Q&A with template fallback
data/                   input data
```