"""
GridWise AI - energy monitoring, forecasting, anomaly detection, optimization and an AI assistant.
Run locally:  streamlit run app.py
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules import anomalies as an
from modules import assistant as asst
from modules import forecasting as fc
from modules import monitoring as mon
from modules import optimizer as opt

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
    return fc.run_forecast(df)


@st.cache_data(show_spinner="Scanning for unusual consumption...")
def run_detection(df, z, ratio):
    return an.detect(df, z, ratio)


def get_api_key():
    try:
        key = st.secrets["GEMINI_API_KEY"]
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")


# ------------------------------------------------------------------ sidebar
st.sidebar.title("⚡ GridWise AI")
sources = ["Simulated Sahiwal campus (demo)"]
if REAL_PATH.exists():
    sources.append("Real buildings (BDG2 sample)")
sources.append("Upload my CSV")
source = st.sidebar.radio("Data source", sources)

if source.startswith("Simulated"):
    df, dropped = load_file(str(SIM_PATH))
    st.sidebar.warning("SIMULATED data modelled on typical campus patterns. Not measured consumption.")
elif source.startswith("Real"):
    df, dropped = load_file(str(REAL_PATH))
    st.sidebar.info("Real hourly meter data from the open Building Data Genome Project 2 (education buildings).")
else:
    up = st.sidebar.file_uploader("CSV with columns: timestamp, building, kwh", type="csv")
    if up is None:
        st.title("GridWise AI")
        st.info("Upload a CSV with one row per building per hour: `timestamp, building, kwh`. "
                "Or choose a demo dataset in the sidebar.")
        st.stop()
    try:
        df, dropped = load_file(up.getvalue(), is_bytes=True)
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        st.stop()
if dropped:
    st.sidebar.caption(f"{dropped} unreadable rows were ignored.")

st.sidebar.subheader("Tariff (ASSUMPTIONS)")
st.sidebar.caption("Editable. These are not verified official rates.")
tariff = dict(
    peak_rate=st.sidebar.number_input("Peak rate (Rs/kWh)", 1.0, 500.0, mon.DEFAULT_TARIFF["peak_rate"], 1.0),
    offpeak_rate=st.sidebar.number_input("Off-peak rate (Rs/kWh)", 1.0, 500.0, mon.DEFAULT_TARIFF["offpeak_rate"], 1.0),
    peak_start=st.sidebar.slider("Peak starts (hour)", 0, 23, mon.DEFAULT_TARIFF["peak_start"]),
    peak_end=st.sidebar.slider("Peak ends (hour)", 1, 24, mon.DEFAULT_TARIFF["peak_end"]),
)
if tariff["peak_start"] >= tariff["peak_end"]:
    st.sidebar.error("Peak start must be before peak end.")
    st.stop()

page = st.sidebar.radio("Page", ["Monitoring", "Forecast & anomalies", "Optimization & solar", "AI assistant"])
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
        c = st.columns(4)
        c[0].metric("MAE (held-out)", f"{s['mae']:.1f} kWh/h")
        c[1].metric("MAPE (held-out)", f"{s['mape']:.1f}%")
        c[2].metric("Baseline MAPE (average week)", f"{b['mape']:.1f}%")
        c[3].metric("Test period", f"{fr['holdout_days']} days")
        st.caption("Error is measured on the last days of your data, which the model never saw during training. "
                   "The baseline predicts the average kWh for each weekday and hour.")
        hist = fr["series"].iloc[-24 * 14:]
        fig = go.Figure()
        fig.add_scatter(x=hist.index, y=hist.values, name="Actual (last 14 days)")
        fig.add_scatter(x=fr["forecast"]["timestamp"], y=fr["forecast"]["predicted_kwh"], name="Forecast")
        pk = fr["forecast"].loc[fr["forecast"].groupby(fr["forecast"]["timestamp"].dt.normalize())["predicted_kwh"].idxmax()]
        fig.add_scatter(x=pk["timestamp"], y=pk["predicted_kwh"], mode="markers", name="Daily peak",
                        marker=dict(color="red", size=7))
        fig.update_layout(yaxis_title="Campus kWh per hour", height=400, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig)
        with st.expander("Peak windows for each forecast day"):
            st.dataframe(fr["peaks"], hide_index=True)

    st.divider()
    st.subheader("Unusual consumption and wastage")
    with st.expander("Detection sensitivity"):
        z = st.slider("Robust z-score threshold (higher = fewer alerts)", 3.0, 8.0, an.DEFAULT_Z, 0.5)
        ratio = st.slider("Minimum multiple of normal load", 1.2, 3.0, an.DEFAULT_RATIO, 0.1)
    flags, events = run_detection(df, z, ratio)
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

# ------------------------------------------------------------------ page 4
else:
    st.title("AI energy assistant")
    st.caption("Every number is calculated by the app. The AI only turns those finished results into plain language.")

    def build_facts():
        k = mon.kpis(dfc)
        tbl = mon.building_table(dfc)
        f = dict(source=source, kpis=k, top_buildings=tbl.head(5).to_dict("records"))
        try:
            fr = run_forecast(df)
            wd = fr["peaks"][fr["peaks"]["weekday"].isin(["Mon", "Tue", "Wed", "Thu", "Fri"])]
            mode = wd.groupby(["peak_start", "peak_end"]).size().idxmax() if len(wd) else ("", "")
            f["forecast"] = dict(mae=fr["scores"]["mae"], mape=fr["scores"]["mape"],
                                 baseline_mape=fr["baseline_scores"]["mape"], holdout_days=fr["holdout_days"],
                                 typical_peak_window=f"{mode[0]} to {mode[1]}")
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
            f["solar"] = dict(best_setup=so_["best_setup"], best_monthly_saving=so_["best_monthly_saving"],
                              kwp=kwp_, batt_kwh=bk_)
        f["assumptions"] = [
            f"Tariffs are assumptions (peak Rs {tariff['peak_rate']:.0f}, off-peak Rs {tariff['offpeak_rate']:.0f} per kWh).",
            "Solar and battery costs and efficiencies are assumptions, not quotes.",
            "Anomalies are statistical: they show when and how much, not why.",
        ] + (["Data is SIMULATED, not measured consumption."] if source.startswith("Simulated") else [])
        return f

    facts = build_facts()
    key = get_api_key()
    if not key:
        st.info("No API key found, so answers use built-in templates.")

    if st.button("Generate audit report", type="primary"):
        with st.spinner("Writing the report..."):
            text, used = asst.generate_report(facts, key)
        st.session_state["report"] = (asst.clean_for_display(text), used)
    if "report" in st.session_state:
        text, used = st.session_state["report"]
        st.caption("Written by AI from the calculated facts." if used else "Template report (AI writer not used).")
        st.markdown(text)
        st.download_button("Download report (.md)", text, file_name="energy_audit_report.md")

    st.divider()
    q = st.text_input("Ask a question", placeholder="Why did the library spike last Tuesday?")
    if q:
        with st.spinner("Thinking..."):
            ans, used = asst.answer_question(q, facts, key)
        st.caption("AI answer from the calculated facts." if used else "Template answer (AI writer not used).")
        st.markdown(ans)