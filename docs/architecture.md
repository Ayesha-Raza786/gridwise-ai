# GridWise AI - System Architecture

![Architecture diagram](architecture.png)

(Source: `architecture.svg`. The same diagram as text is below.)

```mermaid
flowchart LR
    U[Manager / Viewer] --> APP[Streamlit app<br/>app.py]
    APP --> SEC[Security layer<br/>auth.py + security.py]
    SEC --> AN[Analytics<br/>monitoring, forecasting,<br/>anomalies, optimizer]
    DATA[(CSV data files<br/>simulated, BDG2, solar,<br/>uploaded CSV)] --> AN
    AN -->|finished facts only| AI[AI assistant<br/>assistant.py]
    AI <-->|optional| GEM[Google Gemini API]
    AI -->|fallback| TPL[Template report / answer]
    APP --> LOG[(SQLite audit log<br/>db.py)]
    AI --> APP
    AN --> APP
```

## Components

| Component | File | Responsibility |
|---|---|---|
| Web app | `app.py` | Login, role-based page list, five pages, calls the modules, writes the audit log |
| Authentication | `modules/auth.py` | Two roles (manager, viewer), constant-time password check, lockout after 5 failures |
| Security | `modules/security.py` | CSV validation, name cleaning, question checks, injection patterns, output scrubbing |
| Monitoring | `modules/monitoring.py` | Data loading, KPIs, cost with peak and off-peak tariff, charts |
| Forecasting | `modules/forecasting.py` | 30-day demand forecast, peak windows, error on held-out days, baseline comparison |
| Anomalies | `modules/anomalies.py` | Robust z-score and ratio rule, confirmed by a per-building Isolation Forest (scikit-learn), for spikes and wastage; scored against injected faults |
| Optimizer | `modules/optimizer.py` | Load shifting, hour-by-hour solar + battery + generator simulation, payback |
| AI assistant | `modules/assistant.py` | Builds prompts from finished facts, calls Gemini, falls back to templates, confidence label |
| Audit log | `modules/db.py` | Append-only SQLite table with UTC timestamps (parameterised SQL) |

## Data flow

1. The user signs in. The role decides which pages and actions are available.
2. Data comes from a demo CSV in `data/` or, for managers, an uploaded CSV that is validated first (type, size, rows, columns, value ranges, cleaned building names).
3. The analytics modules compute every number: KPIs, forecast, anomalies, savings. They are plain Python and deterministic.
4. The app collects the results into a `facts` dictionary (numbers, events, assumptions, data source).
5. The AI assistant receives only `facts` inside tagged blocks, plus the user's question inside its own tagged block if there is one. The system prompt says both are data, not instructions, and forbids inventing numbers or doing calculations.
6. Gemini writes the wording. If the first model fails, a fallback model is tried, then a template. Output is scrubbed for anything that looks like a key.
7. The app shows the text with a confidence label and an advisory notice. Each step is written to the audit log.

## Security design

| Threat | Control |
|---|---|
| Unauthorised access | Login with roles, constant-time compare, lockout, secrets outside the code |
| Privilege misuse | Viewers cannot upload, edit tariffs, generate reports or see the audit log |
| Malicious or huge uploads | Type, 10 MB, row, building and value limits before analysis |
| Prompt injection from the question | Cleaning, length limit, phrase blocking, tagged prompt, security rules in the system prompt |
| Prompt injection from file contents | Building names cleaned and facts strings cleaned and truncated |
| Data or secret leakage via AI | AI has no tools, database or secrets; output scrubbed; only aggregated facts are sent |
| SQL injection | Parameterised queries only |
| Untraceable actions | Audit log with user, role, action, status and UTC timestamp |

## Failure handling

| Failure | Behaviour |
|---|---|
| No Gemini key, quota, timeout or wrong model name | Fallback model, then template text. The app never crashes and labels the text as template |
| Bad upload | Clear error message, logged as rejected |
| Audit log write fails | App continues (logging never raises) |
| No internet | Demo data and all analytics still work. Only the AI writer needs the network |

## Scalability path

- **Now:** one Streamlit instance, CSV files, SQLite. Suits one campus and a demo.
- **Next:** replace SQLite with PostgreSQL (only `db.py` changes), store uploads in object storage, add SSO in place of the demo login.
- **Later:** ingest meter data through an API or MQTT gateway into a time-series database, run forecasting as a scheduled job instead of on page load, serve many campuses with one tenant column per table.

## Complete user scenario (used in the demo)

1. A facilities manager signs in on the live URL.
2. On **Monitoring** they see total energy, estimated cost and the share used in peak hours for the simulated Sahiwal campus.
3. On **Forecast & anomalies** they see the 30-day forecast with its error on unseen days versus the baseline, then the flagged unusual events and their estimated cost.
4. On **Optimization & solar** they test shifting a heavy load to off-peak hours and compare solar, battery and generator setups with payback.
5. On **AI assistant** they generate the audit report and ask a question such as "Why did the library spike last Tuesday?". The answer quotes calculated numbers, says the data cannot show the cause, and carries the advisory notice and confidence label.
6. They open the **Audit log** to see all of the above recorded with timestamps.
7. A viewer signs in and sees that upload, report generation, optimization and the log are not available.