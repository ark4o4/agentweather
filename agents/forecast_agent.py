"""Forecast Agent: newest features + champion models -> 24h-ahead forecast, saved in the ledger."""
import pandas as pd

from agents.context import AgentContext
from features.schema import TARGET_BASE


def forecast_node(state: dict, ctx: AgentContext) -> dict:
    features: pd.DataFrame = state["features"]
    as_of = features["timestamp"].max()
    seen = features[["timestamp", "city", *TARGET_BASE]].dropna(subset=TARGET_BASE, how="all")
    ctx.store.append("observations", seen, keep_days=ctx.cfg.state_keep_days)
    ledger = ctx.store.read("forecast_ledger")
    have = set(zip(ledger["city"], ledger["origin_time"])) if len(ledger) else set()

    pieces = []
    for city, g in features.groupby("city"):
        g = g.sort_values("timestamp")
        recent = g[g["timestamp"] > g["timestamp"].max() - pd.Timedelta(hours=24)]   # the last 24 hourly origins
        pieces.append(recent[[(city, ts) not in have for ts in recent["timestamp"]]])
    rows = pd.concat(pieces) if pieces else features.head(0)

    if rows.empty:
        return {"as_of": as_of, "n_forecasts": 0,
                "trace": [ctx.decide("forecast", "ledger already up to date", f"as_of {as_of}")]}

    families, source = None, "champions"
    try:
        if ctx.forecaster is None:
            raise RuntimeError("no champion models are available")
        preds = ctx.forecaster.predict(features, rows)
        families = ctx.forecaster.champions
    except Exception as exc:                                   # never leave the ledger empty
        ctx.fail("forecast", "model_inference", exc, "naive forecast (current values) used")
        preds = rows[TARGET_BASE].astype(float)
        source = "naive-fallback"

    issued = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    out = []
    for (idx, r), (_, p) in zip(rows.iterrows(), preds.iterrows()):
        for t in TARGET_BASE:
            if pd.notna(p[t]):
                out.append({"origin_time": r["timestamp"].isoformat(), "city": r["city"], "target": t,
                            "forecast_for": (r["timestamp"] + pd.Timedelta(hours=24)).isoformat(),
                            "value": float(p[t]), "model_family": (families or {}).get(t, source),
                            "issued_at": issued, "run_id": ctx.run_id})
    ctx.store.append("forecast_ledger", out, keep_days=ctx.cfg.state_keep_days)
    detail = f"{len(rows)} origins x {len(TARGET_BASE)} targets from {source}"
    return {"as_of": as_of, "n_forecasts": len(out),
            "trace": [ctx.decide("forecast", f"forecast written ({source})", detail)]}
