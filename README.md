# GridWise AI

Smart energy management for Pakistani campuses. A university (or any building owner) uploads hourly electricity records and gets monitoring, a 30-day demand forecast, alerts for wasted energy, savings simulations (load shifting, solar, battery, backup generator) and an AI assistant that explains the results in plain language.

Built for the DATUM Society GenAI Mastermind (COMSATS University Islamabad, Sahiwal Campus), problem statement **PS-06 GridWise AI**.

**Live app:** https://gridwise-ai-brq7rlc64gotnqk2w3xuck.streamlit.app/
**Demo video:** https://drive.google.com/file/d/1qN7lD39Qehx8QiPM_4fly02tSQAZxjsq/view?usp=sharing
**Demo logins:** given in the submission notes (never stored in this repo).

> The demo data is **simulated** or **public sample data**. Costs use **assumed** tariffs. All AI output is **advisory only**. Verify before acting.

## What it does

1. **Monitoring**: hourly, daily and monthly consumption, building comparison, estimated cost (peak vs off-peak).
2. **Forecasting and anomaly detection**: a 30-day demand forecast with peak windows, plus alerts for spikes and night-time or weekend wastage.
3. **Optimization**: load shifting to off-peak hours, and an hour-by-hour solar + battery + backup-generator comparison with payback.
4. **AI assistant**: plain-language questions and a one-click energy audit report, written only from numbers the app has calculated.
5. **Audit log** (manager only): every important action with a UTC timestamp, stored in SQLite.

## Documentation

| Document | Contents |
|---|---|
| [docs/project_overview.md](docs/project_overview.md) | Problem, solution, users, impact, scalability |
| [docs/architecture.md](docs/architecture.md) | System architecture diagram, data flow, user scenario |
| [docs/ai_and_dataset_disclosure.md](docs/ai_and_dataset_disclosure.md) | Every AI model, library, dataset and external service used, plus limitations |
| [data/data_card.md](data/data_card.md) | Assumptions of the simulated data |

## Input format

One CSV, one row per building per hour:

| Column | Example |
|---|---|
| `timestamp` | 2026-03-14 19:00 |
| `building` | Library |
| `kwh` | 42.5 |

Upload limits: CSV only, 10 MB, 600,000 rows, 50 buildings, no negative kWh. Only managers can upload. Everyone can use the demo datasets in `data/`.

## Run locally

```
python -m pip install -r requirements.txt     # must include scikit-learn (used by the 30-day forecast)
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then edit the values
python -m streamlit run app.py
```

Secrets (see `.env.example` and `.streamlit/secrets.toml.example`):

| Name | Required | Purpose |
|---|---|---|
| `MANAGER_PASSWORD`, `VIEWER_PASSWORD` | yes | Login accounts. If none is set, the app refuses to start the dashboard. |
| `MANAGER_USER`, `VIEWER_USER` | no | Usernames (default `manager` and `viewer`). |
| `GEMINI_API_KEY` | no | Enables the AI writer. Without it the app uses built-in templates. |
| `GEMINI_MODEL` | no | Override the default model. |
| `GRIDWISE_DB` | no | Path of the SQLite audit log. |

Run the tests: `python -m pytest -q tests`

## Roles and security

| | Manager | Viewer |
|---|---|---|
| Monitoring, forecast and anomalies, AI questions | yes | yes |
| Upload CSV, edit tariffs, generate audit report | yes | no |
| Optimization and solar page | yes | no |
| Audit log | yes | no |

- **Login**: accounts come from secrets, passwords are compared in constant time, 5 wrong attempts lock the session for 60 seconds.
- **Input validation**: upload type, size, rows, building count, required columns and value ranges are checked. Building names are cleaned.
- **Prompt-injection protection**: questions are cleaned, length-limited and checked against known injection phrases before reaching the model. The question and the data are sent inside tagged blocks that the system prompt declares to be data, not instructions. Text from uploaded files (building names) is cleaned too.
- **Output scrubbing**: anything that looks like a key or password is removed from AI text.
- **Least privilege for the AI**: the model receives only finished results. It has no tools, no database access and no secrets, so even a successful injection can only change wording.
- **Privacy**: passwords and file contents are never logged. Only simulated or public data is sent to Gemini. Do not upload private data.
- **Secrets** live in Streamlit secrets or environment variables, never in the repo. `.env` and `secrets.toml` are git-ignored.

Limits: this is a simple role-based login suitable for a pilot, not a full identity system (production use would add single sign-on). Prompt-injection filters reduce risk but cannot remove it, which is why the AI is also limited to wording.

## How reliability is handled

- **Every number is computed in code.** The AI only receives finished results and writes the wording. If the API fails, a template report is shown instead.
- **The 30-day forecast is a machine-learning model** (`modules/forecast_ml.py`, scikit-learn gradient boosting). It predicts all 720 hours directly from calendar features and a summary of the 28 days before the forecast starts, so it does not feed on its own guesses. Training only uses data that happened before the test period. How much of the learned correction is applied (none, half or all) is chosen on a validation period just before the test period, so if the correction does not help, the model falls back to the plain 4-week profile.
- **Forecast accuracy** is measured on a held-out final period (30 days, or 14 for short files) that the model never saw, and compared with two baselines: the average week, and the median of the last 4 weeks for each weekday and hour. All three scores are shown in the app. The likely range around the forecast comes from the errors on that test period.
- If scikit-learn is missing or the ML forecast fails, the app falls back to the older calendar-pattern forecast (`modules/forecasting.py`), so the page keeps working.
- **Anomaly detection** combines a statistical rule (robust z-score and ratio to the building's normal weekday/hour load) with an Isolation Forest confirmation per building. It is scored against faults injected at known times into the simulated data. The detector never reads the fault list.
- **Optimization and solar simulation** are plain deterministic Python (no machine learning).
- **Confidence** (High, Moderate or Low) is shown next to AI output and comes from the forecast error on unseen data.
- The demo runs on files saved in this repo and never depends on a live data source. Gemini is the only external service, and the app works without it.

## Data

| File | What it is |
|---|---|
| `data/university_load.csv` | **Simulated** campus, 8 buildings, hourly, Jan to Jun 2026. Produced by `generate_data.py` (seeded, reproducible). Not measured consumption. |
| `data/injected_faults.csv` | Answer key: 24 known faults (spikes, night-time wastage, weekend wastage) used only to score the detector. |
| `data/solar_sahiwal.csv` | **Real** hourly solar output per kWp for Sahiwal from the EU PVGIS service (year 2020, downloaded by `fetch_solar.py`, relabelled to 2016, 2017 and 2026 to match the demo data). Capacity factor 18.6%. |
| `data/solar_sahiwal_simulated.csv` | Earlier simulated solar profile (solar geometry + clear-sky model), kept only as a backup. |
| `data/real_bdg2_sample.csv` | **Real** hourly electricity of 6 education buildings, 2016 to 2017, from the Building Data Genome Project 2, prepared by `prepare_bdg2.py`. |
| `data/data_card.md` | Every assumption of the simulated data in plain language. |
| `data/gridwise.db` | SQLite audit log, created at run time (git-ignored). |

Citation for the real data: Miller, C. et al. "The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition." *Scientific Data* 7, 368 (2020). Check the dataset's license on its GitHub or Zenodo page.

## Results

Measured by this code. Re-run the app to reproduce.

| Test | Data | Result |
|---|---|---|
| Forecast, last 30 days held out | Simulated 8-building campus (`university_load.csv`) | ML model MAPE 8.0% (MAE 21.8 kWh/h); median of the last 4 weeks alone 8.6%; average week 20.0% |
| Forecast, last 30 days held out | Real BDG2 buildings (test period: December 2017) | ML model MAPE 13.1% (MAE 253 kWh/h); median of the last 4 weeks alone **10.0%**; average week 22.8%. On this real data the learned correction did not beat the plain 4-week profile. A winter break in the test month is a likely reason (not verified); the model has no holiday information |
| Forecast, last 30 days held out | Synthetic 5-building test file (`tests/make_test_csv.py`) | ML model MAPE 3.5%, last-4-week profile alone 3.3%, average week 7.1% (very regular data, so these are easy numbers) |
| Anomaly detection | Simulated campus, 24 injected faults | 24 of 24 caught, 0 missed |
| False alarms | Simulated campus | 19 of 43 flagged events were not injected faults; all 19 were in the Auditorium, whose random scheduled events are genuinely unusual for that hour (they are not faults) |

Anomaly results hold for this simulated data and these thresholds. Real buildings have no answer key, so no detection score is claimed for them.

### Offline ML experiments (evidence, not part of the dashboard)

Before building the dashboard forecast, one-hour-ahead models were trained and compared on the real BDG2 data (105,228 validated records, 6 education buildings, chronological train/validation/test split). Models: persistence baseline, linear regression, random forest, XGBoost; chosen per building on validation MAE.

| Building | Selected model | Test MAE (kWh) |
|---|---|---|
| Beverly | Random Forest | 33.68 |
| Kathryn | Random Forest | 25.67 |
| Kelsey | Persistence | 5.47 |
| Lee | XGBoost | 23.49 |
| Robyn | Random Forest | 6.35 |
| Theo | Persistence | 21.67 |
| Campus | Random Forest | 73.97 |

These models predict one hour ahead and need the previous hour, day and week as inputs (`lag_1`, `lag_24`, `lag_168`). Those values do not exist for a forecast 30 days ahead, so these models cannot produce one. The `.joblib` files are stored with Git LFS and are not loaded by the app.

For the 30-day requirement a separate model was built (`modules/forecast_ml.py`). It keeps the same ideas (calendar features, chronological split, comparison with baselines, MAE) but uses only inputs that are known at forecast time. Reproduce its reports and figures with `python src/forecast_30day.py` (outputs go to `reports/` and `reports/figures/`).

## Pakistan context

- Electricity is a large and rising cost for campuses, and peak and off-peak pricing, outages and backup generators are everyday realities. The tool models peak versus off-peak cost, outage hours with generator backup, and solar + battery payback in rupees.
- It works from a plain CSV that any meter reading or billing export can produce, needs no special hardware and runs in a browser on a modest connection.
- Deployment path: start with one campus using monthly or hourly meter exports, validate the alerts with the facilities team, then add live meter feeds. See `docs/project_overview.md`.

## Assumptions to know about

- **Tariffs** (peak Rs 58, off-peak Rs 42, peak 18:00 to 22:00) are placeholders, editable by managers. They are not verified official rates.
- **Solar and battery costs, battery efficiency, generator cost** are assumptions, editable in the app. Payback figures are only as good as these inputs.
- Simulated building sizes are plausible but invented.
- The solar profile is real PVGIS data for one year (2020), repeated for other years. Real output varies from year to year.
- The forecast uses calendar features and the last 28 days of consumption. It does not use weather, holidays or exam timetables, and with less than a year of data it cannot learn yearly seasons. One test period is one test, not a guarantee.
- Anomaly detection shows when and how much, not why. It flags unusually **high** consumption only. Zero or very low readings (outages, meter faults) are not flagged.
- Savings from load shifting and solar are what-if calculations on the data period, not predictions of future bills. The 30-day forecast predicts energy (kWh), not money.

## Out of scope (future work)

Single sign-on, real meter hardware, live IoT feeds, mobile app, Urdu interface, verified tariff compliance, weather-driven forecasting, load-shedding schedules.

## Use of AI assistants in development

AI coding assistants helped write and review parts of this code and documentation. The author reviewed the code and is responsible for it. Details are in [docs/ai_and_dataset_disclosure.md](docs/ai_and_dataset_disclosure.md).

## Project structure

```
app.py                  Streamlit entry point (login, pages, role checks)
generate_data.py        creates the simulated campus data
prepare_bdg2.py         converts real BDG2 data to the app format
inspect_bdg2.py         helper to inspect the BDG2 download
modules/
  monitoring.py         charts and cost
  forecast_ml.py        30-day machine-learning demand forecast, backtest, likely range
  forecasting.py        older calendar-pattern forecast (fallback)
  anomalies.py          spike and wastage detection
  optimizer.py          load shifting, solar + battery simulation
  assistant.py          AI report and Q&A, injection-safe prompts, template fallback
  security.py           input validation, prompt-injection checks, output scrubbing
  auth.py               role-based login
  db.py                 SQLite audit log
tests/                  unit tests for security, auth, db and the assistant
docs/                   overview, architecture, AI and dataset disclosure
data/                   input data
src/                   data validation, feature engineering, model training and the 30-day report script
models/                 saved one-hour-ahead models (.joblib, Git LFS, not used by the app)
reports/                generated CSV reports; reports/figures/ has the charts
.env.example            names of all settings (no real values)
```

## Credits and licenses

Streamlit, pandas, NumPy, Plotly, scikit-learn, Google Gen AI SDK (open-source libraries, see `requirements.txt`). PVGIS (European Commission JRC) for solar data. Building Data Genome Project 2 (public dataset, cited above). Google Gemini API (external service).