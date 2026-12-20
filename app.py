"""
GridWise AI - energy monitoring, forecasting, anomaly detection, optimization and an AI assistant.
Run locally:  streamlit run app.py
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules import anomalies as an
from modules import assistant as asst
from modules import auth
from modules import db
from modules import forecast_ml as fcml
from modules import forecasting as fc
from modules import monitoring as mon
from modules import optimizer as opt
from modules import security as sec

ROOT = Path(__file__).parent
DATA = ROOT / "data"
SIM_PATH, REAL_PATH = DATA / "university_load.csv", DATA / "real_bdg2_sample.csv"
SOLAR_PATH, FAULTS_PATH = DATA / "solar_sahiwal.csv", DATA / "injected_faults.csv"

st.set_page_config(page_title="GridWise AI", page_icon="⚡", layout="wide")


# ------------------------------------------------------------------ cached computations
@st.cache_data(show_spinner=False)
def load_file(path_or_bytes, is_bytes=False):
    return mon.load_load_csv(io.BytesIO(path_or_bytes) if is_bytes else path_or_bytes)


@st.cache_data(show_spinner="Training the forecast model...")
def run_forecast(df):
    try:
        return fcml.run_forecast(df)          # machine-learning 30-day forecast (needs scikit-learn)
    except Exception:
        return fc.run_forecast(df)            # older calendar-pattern forecast, so the page never breaks


@st.cache_data(show_spinner="Scanning for unusual consumption...")
def run_detection(df, z, ratio):
    flags, events = an.detect(df, z, ratio)
    return flags.reset_index(drop=True), events


def get_secret(name):
    try:
        val = st.secrets[name]
        if val:
            return str(val)
    except Exception:
        pass
    return os.environ.get(name)


def get_api_key():
    return get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY")


def get_model():
    return get_secret("GEMINI_MODEL") or asst.DEFAULT_MODEL


# ------------------------------------------------------------------ login (role-based access)
db.init_db()
S = st.session_state


def current_user():
    return S.get("username", "anonymous"), S.get("role", "none")


def log_once(key, action, detail=None, status="ok"):
    """Write one audit record per distinct event per session (Streamlit reruns on every click)."""
    if key in S.setdefault("_logged", set()):
        return
    S["_logged"].add(key)
    u, r = current_user()
    db.log_action(u, r, action, detail, status)


def show_login():
    st.title("⚡ GridWise AI")
    st.caption("Smart energy management for campuses. Please sign in.")
    accounts = auth.configured_accounts(get_secret)
    if not accounts:
        st.error("No accounts are configured. Set MANAGER_PASSWORD and VIEWER_PASSWORD in the Streamlit "
                 "secrets (see .env.example).")
        st.stop()
    wait = auth.lockout_remaining(S.get("failed", 0), S.get("last_fail", 0.0))
    if wait:
        st.error(f"Too many failed attempts. Try again in {wait} seconds.")
        st.stop()
    if S.get("failed", 0) >= auth.MAX_ATTEMPTS:
        S["failed"] = 0
    with st.form("login"):
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        go_ = st.form_submit_button("Sign in", type="primary")
    if go_:
        u = sec.clean_text(u, 50)
        role = auth.check_credentials(u, p, accounts)
        if role:
            S.update(username=u, role=role, failed=0)
            db.log_action(u, role, "login")
            st.rerun()
        S["failed"] = S.get("failed", 0) + 1
        S["last_fail"] = time.time()
        db.log_action(u or "unknown", "none", "login", "wrong username or password", status="failed")
        st.error("Wrong username or password.")
    st.info("Demo accounts are given to the judges in the submission notes. Data shown is simulated or "
            "public sample data.")
    st.stop()


if "role" not in S:
    show_login()
username, role = current_user()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("⚡ GridWise AI")
st.sidebar.caption(f"Signed in as **{username}** ({role})")
if st.sidebar.button("Sign out"):
    db.log_action(username, role, "logout")
    for k in list(S.keys()):
        del S[k]
    st.rerun()

sources = ["Simulated Sahiwal campus (demo)"]
if REAL_PATH.exists():
    sources.append("Real buildings (BDG2 sample)")
if auth.can(role, "upload"):
    sources.append("Upload my CSV")
source = st.sidebar.radio("Data source", sources)

if source.startswith("Simulated"):
    df, dropped = load_file(str(SIM_PATH))
    st.sidebar.warning("SIMULATED data modelled on typical campus patterns. Not measured consumption.")
elif source.startswith("Real"):
    df, dropped = load_file(str(REAL_PATH))
    st.sidebar.info("Real hourly meter data from the open Building Data Genome Project 2 (education buildings).")
else:
    up = st.sidebar.file_uploader("CSV with columns: timestamp, building, kwh (max 10 MB)", type="csv")
    if up is None:
        st.title("GridWise AI")
        st.info("Upload a CSV with one row per building per hour: `timestamp, building, kwh`. "
                "Or choose a demo dataset in the sidebar.")
        st.stop()
    raw = up.getvalue()
    try:
        sec.validate_upload(raw, up.name)
        df, dropped = load_file(raw, is_bytes=True)
        df = sec.validate_dataframe(df)
        log_once(("upload", up.name, len(raw)), "upload",
                 dict(file=sec.clean_text(up.name, 60), bytes=len(raw), rows=len(df),
                      buildings=int(df["building"].nunique())))
    except sec.ValidationError as e:
        log_once(("upload_rejected", up.name, len(raw)), "upload", sec.clean_text(str(e), 200), status="rejected")
        st.error(str(e))
        st.stop()
    except Exception:
        log_once(("upload_error", up.name, len(raw)), "upload", "could not parse", status="error")
        st.error("Could not read the file. Check that it is a CSV with the columns timestamp, building, kwh.")
        st.stop()
if dropped:
    st.sidebar.caption(f"{dropped} unreadable rows were ignored.")

can_tariff = auth.can(role, "edit_tariff")
st.sidebar.subheader("Tariff (ASSUMPTIONS)")
st.sidebar.caption("These are not verified official rates." + ("" if can_tariff else " Only a manager can edit them."))
tariff = dict(
    peak_rate=st.sidebar.number_input("Peak rate (Rs/kWh)", 1.0, 500.0, mon.DEFAULT_TARIFF["peak_rate"], 1.0,
                                      disabled=not can_tariff),
    offpeak_rate=st.sidebar.number_input("Off-peak rate (Rs/kWh)", 1.0, 500.0, mon.DEFAULT_TARIFF["offpeak_rate"], 1.0,
                                         disabled=not can_tariff),
    peak_start=st.sidebar.slider("Peak starts (hour)", 0, 23, mon.DEFAULT_TARIFF["peak_start"], disabled=not can_tariff),
    peak_end=st.sidebar.slider("Peak ends (hour)", 1, 24, mon.DEFAULT_TARIFF["peak_end"], disabled=not can_tariff),
)
if tariff["peak_start"] >= tariff["peak_end"]:
    st.sidebar.error("Peak start must be before peak end.")
    st.stop()

page = st.sidebar.radio("Page", auth.PAGES_BY_ROLE[role])
st.sidebar.caption("AI output is advisory only. Verify before acting.")
log_once(("page", page, source), "view_page", dict(page=page, source=source))
dfc = mon.add_cost(df, tariff)
buildings = sorted(df["building"].unique())

# ------------------------------------------------------------------ page 1
if page == "Monitoring":
    st.title("Smart energy monitoring")
    k = mon.kpis(dfc)
    c = st.columns(4)
    c[0].metric("Total energy", f"{k['total_kwh']:,.0f} kWh")
    c[1].metric("Estimated cost", f"Rs {k['total_cost']:,.0f}")
    c[2].metric("Energy used in peak hours", f"{100 * k['peak_share']:.1f}%")
    c[3].metric("Average per day", f"{k['avg_daily_kwh']:,.0f} kWh")
    st.caption(f"{k['n_buildings']} buildings, {k['start'][:10]} to {k['end'][:10]}. "
               f"Costs use the assumed tariff in the sidebar.")

    a, b = st.columns([1, 3])
    res = a.selectbox("Resolution", ["Hourly", "Daily", "Monthly"], index=1)
    chosen = b.multiselect("Buildings", buildings, default=buildings)
    d0, d1 = df["timestamp"].min().date(), df["timestamp"].max().date()
    start_default = max(d0, d1 - pd.Timedelta(days=14)) if res == "Hourly" else d0
    rng = st.date_input("Date range", (start_default, d1), min_value=d0, max_value=d1)
    if isinstance(rng, tuple) and len(rng) == 2 and chosen:
        m = (df["timestamp"].dt.date >= rng[0]) & (df["timestamp"].dt.date <= rng[1]) & df["building"].isin(chosen)
        sub = df[m]
        st.subheader(f"{res} consumption")
        st.plotly_chart(mon.fig_consumption(sub, res))
    else:
        st.info("Pick at least one building and a start and end date.")

    tbl = mon.building_table(dfc)
    left, right = st.columns(2)
    left.subheader("Building comparison")
    left.plotly_chart(mon.fig_building_comparison(tbl))
    right.subheader("Typical day: weekday vs weekend")
    right.plotly_chart(mon.fig_hourly_profile(df))
    st.subheader("Cost by building (peak vs off-peak)")
    st.plotly_chart(mon.fig_cost_split(dfc))
    st.dataframe(tbl.rename(columns={"total_kwh": "Total kWh", "total_cost": "Cost (Rs)", "peak_kwh": "Peak kWh"}),
                 hide_index=True)

# ------------------------------------------------------------------ page 2
elif page == "Forecast & anomalies":
    st.title("Forecasting and anomaly detection")
    st.subheader("Next 30 days of campus demand")
    try:
        fr = run_forecast(df)
    except ValueError as e:
        st.warning(str(e))
        fr = None
    if fr:
        s, b = fr["scores"], fr["baseline_scores"]
        log_once(("forecast", source), "forecast", dict(source=source, mae=round(s["mae"], 2),
                                                        mape=round(s["mape"], 2), holdout_days=fr["holdout_days"]))
        c = st.columns(4)
        c[0].metric("MAE (held-out)", f"{s['mae']:.1f} kWh/h")
        c[1].metric("MAPE (held-out)", f"{s['mape']:.1f}%")
        c[2].metric("Baseline MAPE (average week)", f"{b['mape']:.1f}%")
        c[3].metric("Test period", f"{fr['holdout_days']} days")
        st.caption("Error is measured on the last days of your data, which the model never saw during training. "
                   "The baseline predicts the average kWh for each weekday and hour.")
        if fr.get("profile_scores"):
            st.caption(f"For comparison, using only the median of the last 4 weeks for each weekday and hour "
                       f"gives MAPE {fr['profile_scores']['mape']:.1f}%. The model starts from that profile and learns a correction. "
                       + fr.get("selection_note", ""))
        fcst = fr["forecast"]
        rate30 = np.where(mon.is_peak(fcst["timestamp"].dt.hour, tariff), tariff["peak_rate"], tariff["offpeak_rate"])
        n30 = float(fcst["predicted_kwh"].sum())
        cost30 = float((fcst["predicted_kwh"].to_numpy() * rate30).sum())
        t3 = st.columns(3)
        t3[0].metric("Predicted energy, next 30 days", f"{n30:,.0f} kWh")
        t3[1].metric("Estimated cost of that", f"Rs {cost30:,.0f}")
        t3[2].metric("Predicted average per day", f"{n30 / 30:,.0f} kWh")
        st.caption(f"Model: {fr.get('model_name', 'calendar-pattern forecast')}. Cost uses the assumed tariff in the sidebar, "
                   "so it is an estimate, not a bill. The forecast does not use weather or holidays.")
        hist = fr["series"].iloc[-24 * 14:]
        fig = go.Figure()
        fig.add_scatter(x=hist.index, y=hist.values, name="Actual (last 14 days)")
        if "upper_kwh" in fr["forecast"]:
            fig.add_scatter(x=fr["forecast"]["timestamp"], y=fr["forecast"]["upper_kwh"], mode="lines",
                            line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=fr["forecast"]["timestamp"], y=fr["forecast"]["lower_kwh"], mode="lines",
                            line=dict(width=0), fill="tonexty", fillcolor="rgba(99,110,250,0.18)",
                            name="Likely range (approx. 80%)", hoverinfo="skip")
        fig.add_scatter(x=fr["forecast"]["timestamp"], y=fr["forecast"]["predicted_kwh"], name="Forecast")
        pk = fr["forecast"].loc[fr["forecast"].groupby(fr["forecast"]["timestamp"].dt.normalize())["predicted_kwh"].idxmax()]
        fig.add_scatter(x=pk["timestamp"], y=pk["predicted_kwh"], mode="markers", name="Daily peak",
                        marker=dict(color="red", size=7))
        fig.update_layout(yaxis_title="Campus kWh per hour", height=400, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig)
        with st.expander("Peak windows for each forecast day"):
            st.dataframe(fr["peaks"], hide_index=True)
        if fr.get("holdout") is not None:
            with st.expander("Backtest: what the model predicted for the hidden test days vs what happened"):
                ho = fr["holdout"]
                figb = go.Figure()
                figb.add_scatter(x=ho["timestamp"], y=ho["actual_kwh"], name="Actual")
                figb.add_scatter(x=ho["timestamp"], y=ho["predicted_kwh"], name="Model")
                figb.add_scatter(x=ho["timestamp"], y=ho["baseline_kwh"], name="Average-week baseline",
                                 line=dict(dash="dot"))
                figb.update_layout(yaxis_title="Campus kWh per hour", height=340, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(figb)
                st.caption("One test period is one test, not proof. The likely range is based on the errors seen here.")
                if fr.get("importance") is not None:
                    st.caption("Which inputs the model relies on (larger = more important; around 0 = no effect):")
                    st.dataframe(fr["importance"].round(4), hide_index=True)

    st.divider()
    st.subheader("Unusual consumption and wastage")
    with st.expander("Detection sensitivity"):
        z = st.slider("Robust z-score threshold (higher = fewer alerts)", 3.0, 8.0, an.DEFAULT_Z, 0.5)
        ratio = st.slider("Minimum multiple of normal load", 1.2, 3.0, an.DEFAULT_RATIO, 0.1)
    flags, events = run_detection(df, z, ratio)
    log_once(("detect", source, z, ratio), "anomaly_scan", dict(source=source, z=z, ratio=ratio, events=len(events)))
    if events.empty:
        st.success("No unusual consumption detected at this sensitivity.")
    else:
        rate = np.where(mon.is_peak(flags["hour"], tariff), tariff["peak_rate"], tariff["offpeak_rate"])
        ev = events.copy()
        ev["excess_cost_rs"] = [
            float((flags.loc[(flags["building"] == r.building) & (flags["flag"]) &
                             (flags["timestamp"] >= r.start) & (flags["timestamp"] <= r.end), "excess_kwh"]
                   * rate[flags.index[(flags["building"] == r.building) & (flags["flag"]) &
                                      (flags["timestamp"] >= r.start) & (flags["timestamp"] <= r.end)]]).sum())
            for r in ev.itertuples()]
        c = st.columns(3)
        c[0].metric("Events flagged", len(ev))
        c[1].metric("Energy above normal", f"{ev['excess_kwh'].sum():,.0f} kWh")
        c[2].metric("Estimated cost of that", f"Rs {ev['excess_cost_rs'].sum():,.0f}")
        st.dataframe(ev.round({"peak_ratio": 1, "excess_kwh": 1, "excess_cost_rs": 0}), hide_index=True)

        pick = st.selectbox("Inspect a building", sorted(ev["building"].unique()))
        bd = flags[flags["building"] == pick]
        last = bd["timestamp"].max()
        win = st.slider("Days shown", 7, 90, 21)
        bd = bd[bd["timestamp"] > last - pd.Timedelta(days=win)]
        fig2 = go.Figure()
        fig2.add_scatter(x=bd["timestamp"], y=bd["kwh"], name="Actual kWh")
        fig2.add_scatter(x=bd["timestamp"], y=bd["expected"], name="Normal for that hour", line=dict(dash="dot"))
        fl = bd[bd["flag"]]
        fig2.add_scatter(x=fl["timestamp"], y=fl["kwh"], mode="markers", name="Flagged",
                         marker=dict(color="red", size=8))
        fig2.update_layout(yaxis_title="kWh", height=380, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig2)

        if source.startswith("Simulated") and FAULTS_PATH.exists():
            with st.expander("How accurate is the detector? (simulated data only)", expanded=True):
                r = an.evaluate(events, pd.read_csv(FAULTS_PATH))
                c = st.columns(4)
                c[0].metric("Injected faults caught", f"{r['caught']} / {r['injected']}")
                c[1].metric("Missed", r["missed"])
                c[2].metric("Events flagged", r["events_total"])
                c[3].metric("False alarms", r["false_alarms"])
                st.dataframe(r["by_type"], hide_index=True)
                if r["false_alarms_by_building"]:
                    st.caption(f"False alarms by building: {r['false_alarms_by_building']}. In this simulation the "
                               "Auditorium has random scheduled events that really are unusual for that hour but are "
                               "not faults, so they count as false alarms here.")
                st.caption("The detector never reads the fault list. It is only used here to score the results.")

# ------------------------------------------------------------------ page 3
elif page == "Optimization & solar":
    st.title("Optimization, solar and battery")
    st.subheader("1. Shift a heavy load to off-peak hours")
    st.caption("Moves part of a building's peak-hour energy to cheaper hours of the same day, "
               "e.g. pumping water into tanks before the evening peak.")
    default_b = opt.default_heavy_load(df, tariff)
    c = st.columns(3)
    bsel = c[0].selectbox("Heavy load", buildings, index=buildings.index(default_b))
    share = c[1].slider("Share of peak energy that can move", 10, 100, 80, 5) / 100
    targets = c[2].multiselect("Target hours", list(range(24)), default=opt.DEFAULT_TARGET_HOURS)
    try:
        sh = opt.shift_load(df, bsel, tariff, share, targets)
        m = st.columns(3)
        m[0].metric("Average monthly saving", f"Rs {sh['avg_monthly_saving']:,.0f}")
        m[1].metric("Energy moved", f"{sh['total_shifted_kwh']:,.0f} kWh")
        m[2].metric("Rate gap", f"Rs {sh['rate_gap']:.0f} / kWh")
        p = sh["profile"]
        fig = go.Figure()
        fig.add_bar(x=p["hour"], y=p["before"], name="Before")
        fig.add_bar(x=p["hour"], y=p["after"], name="After shifting")
        fig.update_layout(barmode="group", xaxis_title="Hour of day", yaxis_title="Average kWh",
                          height=340, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig)
        with st.expander("Monthly breakdown"):
            st.dataframe(sh["monthly"], hide_index=True)
    except ValueError as e:
        sh = None
        st.warning(str(e))

    st.divider()
    st.subheader("2. Solar + battery + backup comparison")
    solar = pd.read_csv(SOLAR_PATH) if SOLAR_PATH.exists() else None
    if solar is None:
        st.warning("data/solar_sahiwal.csv not found.")
        so = None
    else:
        st.caption("Hour-by-hour simulation of the whole campus load. Solar serves load first; the battery charges "
                   "from spare solar and cheap off-peak power and discharges in peak hours or outages.")
        avg_kw = float(df.groupby("timestamp")["kwh"].sum().mean())
        c = st.columns(4)
        kwp = c[0].number_input("Solar size (kWp)", 0.0, 100000.0, float(round(avg_kw, -1) or 10), 10.0)
        bk = c[1].number_input("Battery (kWh)", 0.0, 100000.0, float(round(2 * avg_kw, -1)), 10.0)
        bp = c[2].number_input("Battery power (kW)", 1.0, 100000.0, float(max(round(avg_kw / 2, -1), 5.0)), 10.0)
        outage = c[3].multiselect("Assumed outage hours (backup generator)", list(range(24)), default=[])
        with st.expander("Cost assumptions (editable, not verified)"):
            cc = st.columns(4)
            assum = dict(
                solar_cost_per_kwp=cc[0].number_input("Solar Rs/kWp", 0.0, 1e7, opt.DEFAULT_ASSUMPTIONS["solar_cost_per_kwp"], 5000.0),
                battery_cost_per_kwh=cc[1].number_input("Battery Rs/kWh", 0.0, 1e7, opt.DEFAULT_ASSUMPTIONS["battery_cost_per_kwh"], 5000.0),
                generator_cost_per_kwh=cc[2].number_input("Generator Rs/kWh", 0.0, 1000.0, opt.DEFAULT_ASSUMPTIONS["generator_cost_per_kwh"], 5.0),
                round_trip_eff=cc[3].slider("Battery round-trip efficiency", 0.6, 1.0, opt.DEFAULT_ASSUMPTIONS["round_trip_eff"], 0.01),
            )
        so = opt.simulate(df, solar, tariff, kwp, bk, bp, outage, assum)
        st.caption(so["note"])
        t = so["table"]
        fig = go.Figure(go.Bar(x=t["setup"], y=t["monthly_cost"], text=t["monthly_cost"].map(lambda v: f"Rs {v:,.0f}"),
                               textposition="outside"))
        fig.update_layout(yaxis_title="Estimated monthly energy cost (Rs)", height=360, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig)
        show = t[["setup", "grid_kwh", "generator_kwh", "solar_used_kwh", "monthly_cost", "monthly_saving",
                  "capex", "payback_years"]].rename(columns={"payback_years": "payback (years)"})
        st.dataframe(show, hide_index=True)
        st.caption("Payback = purchase cost / yearly saving, using the assumed prices above. "
                   "Compare with real quotes before deciding.")
        so.update(kwp=kwp, batt_kwh=bk)
        log_once(("solar", source), "optimization", dict(source=source, best=so.get("best_setup"),
                                                          best_monthly_saving=round(float(so.get("best_monthly_saving", 0)))))
    st.caption("Savings and payback are estimates from assumed prices. Get real quotes before investing.")

# ------------------------------------------------------------------ page 5 (manager only)
elif page == "Audit log":
    st.title("Audit log")
    st.caption("Every important action is stored in SQLite with a UTC timestamp. Passwords and file contents are never stored.")
    if not auth.can(role, "view_log"):
        st.error("Only a manager can view the audit log.")
        st.stop()
    kinds = ["(all)", "login", "logout", "upload", "view_page", "forecast", "anomaly_scan", "optimization",
             "report", "question", "blocked_input"]
    pick_a = st.selectbox("Filter by action", kinds)
    rows = db.recent_logs(300, None if pick_a == "(all)" else pick_a)
    st.metric("Total records", db.count_logs())
    if rows:
        st.dataframe(pd.DataFrame(rows).rename(columns={"ts_utc": "time (UTC)"}), hide_index=True)
        st.download_button("Download log (.csv)", pd.DataFrame(rows).to_csv(index=False), file_name="gridwise_audit_log.csv")
    else:
        st.info("No records yet.")

# ------------------------------------------------------------------ page 4
else:
    st.title("AI energy assistant")
    st.caption("Every number is calculated by the app. The AI only turns those finished results into plain language.")
    st.warning(asst.ADVISORY)

    def build_facts():
        k = mon.kpis(dfc)
        tbl = mon.building_table(dfc)
        f = dict(source=source, kpis=k, top_buildings=tbl.head(5).to_dict("records"))
        try:
            fr = run_forecast(df)
            wd = fr["peaks"][fr["peaks"]["weekday"].isin(["Mon", "Tue", "Wed", "Thu", "Fri"])]
            mode = wd.groupby(["peak_start", "peak_end"]).size().idxmax() if len(wd) else ("", "")
            fcst_ = fr["forecast"]
            rate_ = np.where(mon.is_peak(fcst_["timestamp"].dt.hour, tariff), tariff["peak_rate"], tariff["offpeak_rate"])
            f["forecast"] = dict(mae=fr["scores"]["mae"], mape=fr["scores"]["mape"],
                                 baseline_mape=fr["baseline_scores"]["mape"], holdout_days=fr["holdout_days"],
                                 typical_peak_window=f"{mode[0]} to {mode[1]}",
                                 model=fr.get("model_name", "calendar-pattern forecast"),
                                 next30_kwh=round(float(fcst_["predicted_kwh"].sum())),
                                 next30_cost_rs=round(float((fcst_["predicted_kwh"].to_numpy() * rate_).sum())))
        except ValueError:
            pass
        flags, events = run_detection(df, an.DEFAULT_Z, an.DEFAULT_RATIO)
        if not events.empty:
            rate = np.where(mon.is_peak(flags["hour"], tariff), tariff["peak_rate"], tariff["offpeak_rate"])
            exc_cost = float((flags["excess_kwh"] * rate).sum())
            evl = events.copy()
            evl["weekday"] = evl["start"].dt.strftime("%A")
            for c_ in ("start", "end"):
                evl[c_] = evl[c_].dt.strftime("%Y-%m-%d %H:%M")
            recs = evl.to_dict("records")
            f["anomalies"] = dict(n_events=len(evl), total_excess_kwh=float(events["excess_kwh"].sum()),
                                  total_excess_cost=exc_cost, top_events=recs[:5], all_events=recs)
        b = opt.default_heavy_load(df, tariff)
        try:
            sh = opt.shift_load(df, b, tariff, 0.8)
            f["load_shift"] = dict(building=b, share=0.8, target="00:00-06:00",
                                   avg_monthly_saving=sh["avg_monthly_saving"])
        except ValueError:
            pass
        if SOLAR_PATH.exists():
            avg_kw = float(df.groupby("timestamp")["kwh"].sum().mean())
            kwp_, bk_ = float(round(avg_kw, -1) or 10), float(round(2 * avg_kw, -1))
            so_ = opt.simulate(df, pd.read_csv(SOLAR_PATH), tariff, kwp_, bk_, max(round(avg_kw / 2, -1), 5.0), [])
            t_ = so_["table"]
            f["solar"] = dict(best_setup=so_["best_setup"], best_monthly_saving=so_["best_monthly_saving"],
                              kwp=kwp_, batt_kwh=bk_)
            try:
                s_sol, c_sol = float(t_["monthly_saving"].iloc[1]), float(t_["capex"].iloc[1])
                s_bat, c_bat = float(t_["monthly_saving"].iloc[2]), float(t_["capex"].iloc[2])
                f["solar"]["solar_only_saving"] = s_sol
                f["solar"]["solar_only_payback_years"] = round(c_sol / (12 * s_sol), 1) if s_sol > 0 else None
                extra = s_bat - s_sol
                f["solar"]["battery_extra_saving"] = extra
                f["solar"]["battery_own_payback_years"] = round((c_bat - c_sol) / (12 * extra), 1) if extra > 0 else None
            except Exception:
                pass
        f["assumptions"] = [
            f"Tariffs are assumptions (peak Rs {tariff['peak_rate']:.0f}, off-peak Rs {tariff['offpeak_rate']:.0f} per kWh).",
            "Solar and battery costs and efficiencies are assumptions, not quotes.",
            "Anomalies come from a statistical rule confirmed by an Isolation Forest: they show when and how much, not why.",
        ] + (["Data is SIMULATED, not measured consumption."] if source.startswith("Simulated") else [])
        return f

    facts = build_facts()
    key = get_api_key()
    if not key:
        st.info("No API key found, so answers use built-in templates.")

    conf, why = asst.confidence_label(facts)
    st.info(f"**Confidence: {conf}.** {why}")

    # Identifies the data + tariff a report or answer was made for, so old text is never shown for new data.
    ctx = (source, tuple(sorted(tariff.items())), len(df), round(float(df["kwh"].sum())))
    st.caption(f"Based on: {source}, {mon.kpis(dfc)['start'][:10]} to {mon.kpis(dfc)['end'][:10]}, "
               f"tariff Rs {tariff['peak_rate']:.0f} peak / Rs {tariff['offpeak_rate']:.0f} off-peak.")

    if auth.can(role, "report"):
        if st.button("Generate audit report", type="primary"):
            with st.spinner("Writing the report..."):
                text, used = asst.generate_report(facts, key, get_model())
            S["report"] = (asst.clean_for_display(text), used, ctx)
            db.log_action(username, role, "report", dict(source=source, used_ai=used, chars=len(text),
                                                         confidence=conf))
    else:
        st.caption("Generating the full audit report is a manager action. You can still ask questions below.")
    rep = S.get("report")
    if rep and (len(rep) < 3 or rep[2] != ctx):
        st.warning("The last report was made for a different dataset or tariff, so it is hidden. "
                   "Generate it again for the data shown above.")
    elif rep:
        text, used, _ = rep
        st.caption("Written by AI from the calculated facts." if used else "Template report (AI writer not used).")
        st.markdown(text)
        st.caption(asst.ADVISORY)
        st.download_button("Download report (.md)", text + "\n\n---\n" + asst.ADVISORY,
                           file_name="energy_audit_report.md")

    st.divider()
    q = st.text_input("Ask a question", placeholder="Why did the library spike last Tuesday?",
                      max_chars=sec.MAX_QUESTION_CHARS)
    if q and S.get("last_key") != (q, ctx):
        clean_q, allowed, reason = sec.sanitize_question(q)
        if not allowed:
            db.log_action(username, role, "blocked_input", sec.clean_text(reason, 120), status="blocked")
            S["last_key"], S["last_a"] = (q, ctx), (reason, False)
        else:
            with st.spinner("Thinking..."):
                ans, used = asst.answer_question(clean_q, facts, key, get_model())
            db.log_action(username, role, "question", dict(chars=len(clean_q), used_ai=used))
            S["last_key"], S["last_a"] = (q, ctx), (ans, used)
    if q and "last_a" in S:
        ans, used = S["last_a"]
        st.caption("AI answer from the calculated facts." if used else "Template answer or notice (AI writer not used).")
        st.markdown(ans)
        st.caption("Advisory only. Verify before acting.")