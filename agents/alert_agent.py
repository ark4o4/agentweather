"""Alert Agent: fixed rules decide WHAT is hazardous; the LLM only words the alert (template fallback)."""
import pandas as pd

from agents.context import AgentContext
from agents.curve import latest_curve
from agents.rules import GUIDANCE, TITLES, Finding, evaluate_city, template_alert

SYSTEM = ("You write short public weather alerts for a Florida audience. Use ONLY the facts you are given. "
          "Never invent numbers, places or times. Plain language, no markdown, no emojis.")


def _prompt(city: str, f: Finding) -> str:
    g = GUIDANCE[f.hazard]
    return (f"City: {city}\nHazard: {TITLES[f.hazard]}\nSeverity: {f.level}\n"
            f"Forecast fact: {f.detail}, expected around {f.time.strftime('%A %H:%M UTC')}\n"
            f"Alert threshold crossed: {f.threshold:g}\n"
            f"Advice - general public: {g['general_public']}\nAdvice - sensitive groups: {g['sensitive_groups']}\n"
            f"Advice - outdoor workers: {g['outdoor_workers']}\n\n"
            "Write the alert in at most 90 words: one headline sentence with the severity and city, then one line "
            "each starting 'General public:', 'Sensitive groups:' and 'Outdoor workers:'.")


def alert_node(state: dict, ctx: AgentContext) -> dict:
    ledger = ctx.store.read("forecast_ledger")
    now = state["as_of"]
    prev = ctx.store.read("alerts")
    prev_active = prev[prev["active"].astype(str).str.lower() == "true"] if len(prev) else prev
    rows, new, seen = [], [], set()
    stamp = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")

    for city in sorted(ledger["city"].unique()) if len(ledger) else []:
        for f in evaluate_city(latest_curve(ledger, city, now)):
            alert_id = f"{city}|{f.hazard}|{f.level}|{f.time.date()}"
            seen.add(alert_id)
            old = prev[prev["alert_id"] == alert_id] if len(prev) else prev
            if len(old):
                r = old.iloc[0].to_dict()
                r.update(last_seen=stamp, active=True, peak_value=max(float(r["peak_value"]), f.value),
                         run_id=ctx.run_id)
            else:
                res = ctx.llm.generate("alert", f"{city}:{f.hazard}:{f.level}", SYSTEM, _prompt(city, f),
                                       fallback=lambda c=city, ff=f: template_alert(c, ff),
                                       validate=lambda t, c=city: c.lower() in t.lower() and len(t) < 1500,
                                       max_tokens=1200)
                r = {"alert_id": alert_id, "city": city, "hazard": f.hazard, "level": f.level, "first_seen": stamp,
                     "last_seen": stamp, "active": True, "peak_value": f.value, "peak_time": f.time.isoformat(),
                     "threshold": f.threshold, "text": res.text, "text_source": "llm" if res.used_llm else "template",
                     "run_id": ctx.run_id}
                new.append(r)
            rows.append(r)

    resolved = [i for i in (prev_active["alert_id"] if len(prev_active) else []) if i not in seen]
    if len(prev):
        keep = prev[~prev["alert_id"].isin(set(seen))].copy()
        keep.loc[keep["alert_id"].isin(resolved), "active"] = False
        merged = pd.concat([keep, pd.DataFrame(rows)], ignore_index=True) if rows else keep
        ctx.store.write("alerts", merged)
    elif rows:
        ctx.store.append("alerts", rows)
    for r in new:
        ctx.store.session["alerts"].append(r)

    detail = f"{len(rows)} active, {len(new)} new, {len(resolved)} resolved"
    decision = "new alerts issued" if new else ("no hazard expected" if not rows else "alerts unchanged")
    return {"active_alerts": rows, "new_alerts": new, "trace": [ctx.decide("alert", decision, detail)]}
