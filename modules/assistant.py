"""
Module 4: GenAI Energy Assistant
The LLM only receives FINISHED results (the `facts` dictionary) and writes the wording.
It never calculates anything. If the API key is missing or the call fails, a
template-based report / answer is returned instead, so the app never crashes.
"""
from __future__ import annotations

import json
import re

# On failure the app falls back to the template, so a wrong name cannot break the demo.
DEFAULT_MODEL = "gemini-3.8-flash"

REPORT_SYSTEM = (
    "You are an energy-audit writer for a university facilities manager. "
    "Write ONLY from the JSON facts you are given. Never invent numbers, buildings, dates or causes, "
    "and do not do your own calculations: quote the numbers exactly as given. "
    "If the facts do not explain something, say that the data cannot show it; you may suggest possible "
    "causes but label them clearly as hypotheses to check. Mention that data is simulated or assumed "
    "when the facts say so. Use plain language, short paragraphs and the headings: "
    "Summary, Where the electricity goes, Forecast, Unusual consumption, Savings opportunities, "
    "Assumptions and limits."
)
QA_SYSTEM = (
    "You answer questions for an energy manager using ONLY the JSON facts provided. "
    "Quote numbers exactly as given; never calculate or invent. If the facts cannot answer the question, "
    "say so plainly and say what data would be needed. Possible causes may be offered only as "
    "hypotheses to check. Keep the answer under 150 words."
)


# def _call_llm(system: str, user: str, api_key: str, model: str, max_tokens: int = 1400) -> str:
#     import anthropic
#     client = anthropic.Anthropic(api_key=api_key, timeout=40.0)
#     msg = client.messages.create(model=model, max_tokens=max_tokens, system=system,
#                                  messages=[{"role": "user", "content": user}])
#     return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()

def _call_llm(
    system: str,
    user: str,
    api_key: str,
    model: str,
    max_tokens: int = 1400
) -> str:
    """Generate text using Google's Gemini API."""

    from google import genai

    client = genai.Client(api_key=api_key)

    try:
        response = client.models.generate_content(
            model=model,
            contents=user,
            config={
                "system_instruction": system,
                "max_output_tokens": max_tokens,
                "temperature": 0.2,
            }
        )

        return (response.text or "").strip()

    finally:
        client.close()


def _fmt(n, digits=0):
    try:
        return f"{float(n):,.{digits}f}"
    except (TypeError, ValueError):
        return str(n)


# ------------------------------------------------------------------ template fallback

def template_report(f: dict) -> str:
    k = f.get("kpis", {})
    lines = ["# Energy audit report", ""]
    lines += ["## Summary",
              f"Data source: {f.get('source', 'n/a')}. Period: {k.get('start', '?')[:10]} to {k.get('end', '?')[:10]} "
              f"({k.get('days', '?')} days, {k.get('n_buildings', '?')} buildings).",
              f"Total consumption was {_fmt(k.get('total_kwh'))} kWh with an estimated cost of "
              f"Rs {_fmt(k.get('total_cost'))} (tariffs are assumptions). "
              f"{_fmt(100 * k.get('peak_share', 0), 1)}% of energy was used in peak hours.", ""]
    top = f.get("top_buildings", [])
    if top:
        lines += ["## Where the electricity goes"]
        lines += [f"- {b['building']}: {_fmt(b['total_kwh'])} kWh ({_fmt(b['share_of_total_%'], 1)}% of total), "
                  f"Rs {_fmt(b['total_cost'])}" for b in top]
        lines.append("")
    fc = f.get("forecast")
    if fc:
        lines += ["## Forecast",
                  f"On a held-out test of {fc['holdout_days']} days the model's error was MAE {_fmt(fc['mae'], 1)} kWh/h "
                  f"and MAPE {_fmt(fc['mape'], 1)}% (a simple average-week baseline had MAPE {_fmt(fc['baseline_mape'], 1)}%).",
                  f"Expected daily peak window next month: {fc.get('typical_peak_window', 'n/a')}.", ""]
    an = f.get("anomalies")
    if an:
        lines += ["## Unusual consumption",
                  f"{an['n_events']} unusual events were flagged, with about {_fmt(an['total_excess_kwh'])} kWh above normal "
                  f"(roughly Rs {_fmt(an['total_excess_cost'])})."]
        lines += [f"- {e['building']}, {e['start']} to {e['end']}: {e['type']}, {_fmt(e['excess_kwh'])} kWh extra"
                  for e in an.get("top_events", [])]
        lines.append("")
    sh, so = f.get("load_shift"), f.get("solar")
    if sh or so:
        lines.append("## Savings opportunities")
        if sh:
            lines.append(f"- Shifting {_fmt(100 * sh['share'])}% of the peak-hour energy of {sh['building']} to off-peak hours "
                         f"({sh['target']}) would save about Rs {_fmt(sh['avg_monthly_saving'])} per month.")
        if so:
            lines.append(f"- {so['best_setup']} ({_fmt(so['kwp'])} kWp solar, {_fmt(so['batt_kwh'])} kWh battery) would save about "
                         f"Rs {_fmt(so['best_monthly_saving'])} per month under the assumed costs.")
        lines.append("")
    lines += ["## Assumptions and limits"] + [f"- {a}" for a in f.get("assumptions", [])]
    lines.append("")
    lines.append("_This report was generated from a template because the AI writer was not used._")
    return "\n".join(lines)


def _mentioned_buildings(q: str, facts: dict) -> list[str]:
    names = [b["building"] for b in facts.get("top_buildings", [])] + \
            [e["building"] for e in facts.get("anomalies", {}).get("top_events", [])]
    return [n for n in dict.fromkeys(names) if n.lower() in q.lower()]


def template_answer(question: str, f: dict) -> str:
    q = question.lower()
    k = f.get("kpis", {})
    events = f.get("anomalies", {}).get("all_events", [])
    blds = _mentioned_buildings(question, f)
    parts = []
    if any(w in q for w in ("spike", "unusual", "anomal", "why", "waste", "night")):
        sel = [e for e in events if not blds or e["building"] in blds]
        days = [d for d in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday") if d in q]
        if days:
            on_day = [e for e in sel if e["weekday"].lower() in days]
            if not on_day:
                parts.append(f"No flagged event on a {days[0].title()}"
                             + (f" for {', '.join(blds)}" if blds else "") + ". Other flagged events are listed in the app.")
                sel = []
            else:
                sel = on_day
        if sel:
            parts.append("Flagged events that match your question:")
            parts += [f"- {e['building']}, {e['start']} to {e['end']} ({e['weekday']}): {e['type']}, "
                      f"{_fmt(e['excess_kwh'])} kWh above normal, up to {e['peak_ratio']}x the usual level."
                      for e in sel[:5]]
            parts.append("The data shows when and how much, but not why. Check equipment schedules, events and "
                         "manual overrides for those times.")
        elif not parts:
            parts.append("No flagged event matches that building or day.")
    elif any(w in q for w in ("forecast", "predict", "next", "peak")):
        fc = f.get("forecast")
        parts.append(f"Forecast error on held-out data: MAE {_fmt(fc['mae'], 1)} kWh/h, MAPE {_fmt(fc['mape'], 1)}%. "
                     f"Typical daily peak window: {fc.get('typical_peak_window', 'n/a')}." if fc else "No forecast is available.")
    elif any(w in q for w in ("save", "saving", "solar", "battery", "shift", "cost")):
        sh, so = f.get("load_shift"), f.get("solar")
        if sh:
            parts.append(f"Load shifting ({sh['building']}): about Rs {_fmt(sh['avg_monthly_saving'])} per month.")
        if so:
            parts.append(f"Best solar option: {so['best_setup']}, about Rs {_fmt(so['best_monthly_saving'])} per month saved.")
        parts.append(f"Estimated total cost for the period: Rs {_fmt(k.get('total_cost'))} (assumed tariffs).")
    else:
        parts.append(f"Total consumption: {_fmt(k.get('total_kwh'))} kWh, estimated cost Rs {_fmt(k.get('total_cost'))}. "
                     "Ask about spikes, the forecast, or savings for more detail.")
    parts.append("\n_Answered from a template because the AI writer was not used._")
    return "\n".join(parts)


# ------------------------------------------------------------------ public functions

def generate_report(facts: dict, api_key: str | None, model: str = DEFAULT_MODEL) -> tuple[str, bool]:
    """Returns (markdown_text, used_llm)."""
    if api_key:
        try:
            text = _call_llm(REPORT_SYSTEM, "FACTS (JSON):\n" + json.dumps(_trim(facts), default=str), api_key, model)
            if text:
                return text, True
        except Exception:
            pass
    return template_report(facts), False


def answer_question(question: str, facts: dict, api_key: str | None, model: str = DEFAULT_MODEL) -> tuple[str, bool]:
    if api_key:
        try:
            user = f"FACTS (JSON):\n{json.dumps(_trim(facts), default=str)}\n\nQUESTION: {question}"
            text = _call_llm(QA_SYSTEM, user, api_key, model, max_tokens=500)
            if text:
                return text, True
        except Exception:
            pass
    return template_answer(question, facts), False


def _trim(facts: dict, max_events: int = 40) -> dict:
    """Keep the prompt small: cap the event list."""
    f = json.loads(json.dumps(facts, default=str))
    ev = f.get("anomalies", {}).get("all_events")
    if ev and len(ev) > max_events:
        f["anomalies"]["all_events"] = ev[:max_events]
    return f


def clean_for_display(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()