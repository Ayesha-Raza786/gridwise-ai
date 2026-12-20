# GridWise AI - Project Overview

**Problem statement:** PS-06 GridWise AI, smart energy management and resource optimization.
**Author:** Ayesha Raza (SP23-BCS-028), COMSATS University Islamabad, Sahiwal Campus.
**Live app:** https://gridwise-ai-brq7rlc64gotnqk2w3xuck.streamlit.app/ | **Code:** https://github.com/Ayesha-Raza786/gridwise-ai | **Video:** VIDEO_LINK_HERE

## The problem

Campuses in Pakistan pay a large and unpredictable electricity bill. Most facilities teams only see a monthly total, so they cannot tell which building uses the most, when the peak happens, whether a building is wasting power at night or on weekends, or whether solar, a battery or moving loads to cheaper hours would pay back. Peak and off-peak prices, outages and backup generators make the decisions harder, and most existing tools need special hardware or paid software.

## The solution

GridWise AI turns a plain CSV of hourly electricity readings into decisions. It works in a browser and needs no special hardware.

- **Monitor:** consumption by hour, day, month and building, with cost split into peak and off-peak.
- **Predict:** a 30-day demand forecast with peak windows, with its error measured on days the model never saw and compared with a simple baseline.
- **Detect:** spikes and night-time or weekend wastage, with the extra kWh and rupees.
- **Optimize:** shifting heavy loads to off-peak hours, and comparing solar, battery and generator setups hour by hour with payback.
- **Explain:** an AI assistant writes an energy audit report and answers questions in plain language, using only numbers the app has calculated.

## Role of AI

AI is used where it adds value and is kept away from where it could cause harm. Statistical and machine-learning methods produce the forecast and the alerts. Generative AI (Google Gemini) turns the finished results into readable reports and answers. It never calculates, never sees secrets and has no tools. Outputs show a confidence label, state their limits and are marked advisory.

## Who it is for

- **Facilities and energy managers:** upload data, review alerts, generate audit reports, test savings options.
- **Administrators and viewers:** read dashboards and ask questions without changing data.

## Governance and responsible use

Role-based login, input validation, prompt-injection protection, output scrubbing, an audit log with timestamps, clear labelling of simulated and assumed data, and an advisory notice on all AI output.

## Real-world impact

| Area | Expected benefit | Basis |
|---|---|---|
| Cost | Lower bills by moving flexible loads to off-peak hours | App estimate on the demo data: shifting 80% of the peak-hour energy of the Water Pumps to off-peak hours saves about **Rs 48,828 per month**, using assumed tariffs (peak Rs 58, off-peak Rs 42) |
| Waste | Faster detection of night-time and weekend wastage | 24 of 24 injected faults caught in simulation |
| Planning | Better view of peak demand and solar and battery payback | Forecast error 8.0% on the simulated campus and 13.1% on real BDG2 data over 30 hidden days (the average-week baseline scored 20.0% and 22.8%) |
| Accountability | A record of who looked at or changed what | Audit log |

These figures come from simulated and assumed data. A pilot with real meter data is needed to confirm them.

## Deployment pathway

1. **Pilot (weeks):** one campus exports hourly or monthly readings to CSV, a manager uploads them, the facilities team checks the alerts against what they know.
2. **Calibrate:** replace placeholder tariffs and equipment prices with the real bill and real quotes, replace the placeholder solar file with NASA POWER or PVGIS data for the site.
3. **Connect:** feed readings automatically from smart meters or a data logger.
4. **Expand:** more campuses, hospitals, factories and municipal buildings, each in its own workspace.

## Scalability

The analytics are plain Python and work per building, so they scale by data size, not by complexity. The storage layer is isolated in one file, so SQLite can be replaced by PostgreSQL, and forecasting can move to scheduled jobs when data grows. See `docs/architecture.md`.

## Constraints of Pakistan's context that shaped the design

- Works from CSV exports, so no meter replacement is needed.
- Runs in a standard browser on a modest connection, and the dashboards still work offline from the AI writer.
- Models peak and off-peak pricing, outage hours and generator backup.
- Rupee costs and editable assumptions instead of fixed foreign tariffs.

## Limits

Demo data is simulated or public sample data. Tariffs, equipment costs and the solar profile are assumptions. The forecast ignores weather. Anomalies show when, not why. Results must be verified on real data before any investment decision.