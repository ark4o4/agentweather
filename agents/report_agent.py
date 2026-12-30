"""Weather Report Agent: a news-style report from the forecasts and alerts (daily, and after a new alert)."""
import numpy as np
import pandas as pd

from agents.context import AgentContext
from agents.curve import aqi_category, compass, latest_curve, prevailing_wind_deg

SYSTEM = ("You are a friendly local-news weather presenter in Florida. Use ONLY the numbers and alerts in the data "
          "you are given. Never invent figures. Plain text, no markdown, no emojis.")


def city_facts(curve: pd.DataFrame) -> dict | None:
    if curve.empty:
        return None
    f = {"temp_min": curve["temperature_c"].min(), "temp_max": curve["temperature_c"].max(),
         "feels_like_max": curve["heat_index_c"].max(), "aqi_max": curve["aqi"].max(),
         "rain_prob_max": curve["rain_probability"].max(), "rain_total_mm": curve["precipitation_mm"].sum(),
         "uv_max": curve["uv_index"].max(), "wind_max": curve["wind_speed_kmh"].max(),
         "humidity_mean": curve["humidity_pct"].mean(), "hours": len(curve)}
    f["wind_from"] = compass(prevailing_wind_deg(curve)) if "wind_direction_deg" in curve else "n/a"
    f["aqi_category"] = aqi_category(f["aqi_max"])
    return f


def template_report(date: str, facts: dict, alerts: list[dict]) -> str:
    head = ("Alerts are in effect: " + "; ".join(f"{a['level']} {a['hazard'].replace('_', ' ')} in {a['city']}"
                                                 for a in alerts) + "."
            if alerts else "No weather hazards are expected in the next 24 hours.")
    lines = [f"Florida weather outlook for {date}", head, ""]
    for city, f in facts.items():
        lines.append(f"{city}: temperatures between {f['temp_min']:.0f} and {f['temp_max']:.0f} °C "
                     f"(feels like up to {f['feels_like_max']:.0f} °C), humidity near {f['humidity_mean']:.0f}%. "
                     f"Chance of rain peaks at {f['rain_prob_max']:.0f}% with about {f['rain_total_mm']:.1f} mm in total. "
                     f"Winds up to {f['wind_max']:.0f} km/h from the {f['wind_from']}, UV index up to {f['uv_max']:.0f}. "
                     f"Air quality: {f['aqi_category']} (AQI up to {f['aqi_max']:.0f}).")
    return "\n".join(lines)


def _prompt(date: str, facts: dict, alerts: list[dict]) -> str:
    body = "\n".join(f"- {c}: temp {f['temp_min']:.0f}-{f['temp_max']:.0f} C, feels-like max {f['feels_like_max']:.0f} C, "
                     f"humidity {f['humidity_mean']:.0f}%, rain chance max {f['rain_prob_max']:.0f}%, rain total "
                     f"{f['rain_total_mm']:.1f} mm, wind max {f['wind_max']:.0f} km/h from {f['wind_from']}, "
                     f"UV max {f['uv_max']:.0f}, AQI max {f['aqi_max']:.0f} ({f['aqi_category']})" for c, f in facts.items())
    al = "\n".join(f"- {a['level']} {a['hazard'].replace('_', ' ')} in {a['city']}" for a in alerts) or "- none"
    return (f"Date: {date}\nForecast for the next 24 hours:\n{body}\nActive alerts:\n{al}\n\n"
            "Write a news-style weather report of at most 200 words: a headline, one short paragraph per city, "
            "and a closing line. Mention every alert.")


def should_report(ctx: AgentContext, state: dict) -> tuple[bool, str]:
    if ctx.force_report:
        return True, "manual"
    if state.get("new_alerts"):
        return True, "new_alert"
    reports = ctx.store.read("reports")
    now = pd.Timestamp.now(tz="UTC")
    if reports.empty:
        return True, "first_report"
    last = reports["created_at"].max()
    if now.hour >= ctx.cfg.report_hour_utc and last.date() < now.date():
        return True, "daily"
    if now - last > pd.Timedelta(hours=30):
        return True, "daily_overdue"
    return False, ""


def gate_node(state: dict, ctx: AgentContext) -> dict:
    go, why = should_report(ctx, state)
    return {"do_report": go, "report_trigger": why,
            "trace": [ctx.decide("report_gate", f"write report ({why})" if go else "no report needed",
                                 f"new alerts: {len(state.get('new_alerts', []))}")]}


def report_node(state: dict, ctx: AgentContext) -> dict:
    ledger, now = ctx.store.read("forecast_ledger"), state["as_of"]
    facts = {c: f for c in sorted(ledger["city"].unique()) if (f := city_facts(latest_curve(ledger, c, now)))}
    alerts = state.get("active_alerts", [])
    if not facts:
        return {"trace": [ctx.decide("report", "skipped", "no forecast curve available yet")]}
    date = now.strftime("%A %d %B %Y")
    res = ctx.llm.generate("report", "daily_report", SYSTEM, _prompt(date, facts, alerts),
                           fallback=lambda: template_report(date, facts, alerts),
                           validate=lambda t: all(c.lower() in t.lower() for c in facts), max_tokens=2000)
    stamp = pd.Timestamp.now(tz="UTC")
    ctx.store.append("reports", [{"report_id": f"{stamp:%Y%m%dT%H%M%S}", "created_at": stamp.isoformat(timespec="seconds"),
                                  "trigger": state.get("report_trigger", ""), "text": res.text,
                                  "text_source": "llm" if res.used_llm else "template", "run_id": ctx.run_id}],
                     keep_days=ctx.cfg.state_keep_days)
    return {"report_text": res.text, "trace": [ctx.decide("report", "report written",
                                                           f"source={'llm' if res.used_llm else 'template'} ({res.status})")]}
