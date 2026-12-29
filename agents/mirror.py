"""Mirror the agent logs to the Hopsworks Feature Store (best effort, throttled).

The CSV files in state/ are the working store (the dashboard and the next run read them). The Feature
Store keeps a copy: a typed `forecast_ledger` group and a single `agent_logs` group (one row per
event, with a `kind` column) so that a run launches two Spark jobs, not eight."""
import json
import logging

import pandas as pd

from agents.state_store import StateStore

logger = logging.getLogger(__name__)
EVENT_TIME = {"alerts": "last_seen", "reports": "created_at", "llm_calls": "ts", "failures": "ts",
              "drift_log": "ts", "decisions": "ts", "runs": "started"}


def _epoch(ts: pd.Series) -> pd.Series:
    ts = pd.to_datetime(ts, utc=True)
    return ((ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")


def build_frames(store: StateStore, since: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    led = store.read("forecast_ledger")
    led = led[led["issued_at"] > since].copy() if len(led) else led
    if len(led):
        led["origin_epoch"] = _epoch(led["origin_time"])
        led["issued_at"] = led["issued_at"].astype(str)
    events = []
    for table, col in EVENT_TIME.items():
        df = store.read(table)
        if df.empty:
            continue
        df = df[df[col] > since]
        for i, r in enumerate(df.to_dict("records")):
            r = {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in r.items()}
            ts = pd.Timestamp(r[col]) if r.get(col) else pd.Timestamp.now(tz="UTC")
            events.append({"event_id": f"{table}-{ts:%Y%m%dT%H%M%S}-{i}", "kind": table,
                           "ts_epoch": int((ts - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds()),
                           "run_id": str(r.get("run_id", "")), "payload": json.dumps(r, default=str)})
    return led, pd.DataFrame(events)


def mirror_to_feature_store(store: StateStore, fs, every_hours: int = 6, force: bool = False) -> dict:
    last = store.marker("last_mirror")
    now = pd.Timestamp.now(tz="UTC")
    if not force and last and now - pd.Timestamp(last) < pd.Timedelta(hours=every_hours):
        return {"status": "skipped", "next_in_hours": round(every_hours - (now - pd.Timestamp(last)).total_seconds() / 3600, 1)}
    since = pd.Timestamp(last) if last else pd.Timestamp("2000-01-01", tz="UTC")
    led, events = build_frames(store, since)
    from features.store import upsert_frame
    counts = {"ledger": len(led), "events": len(events)}
    if len(led):
        upsert_frame(fs, "forecast_ledger", 1, led, ["city", "target", "origin_epoch"], "origin_epoch",
                     "Every forecast the Forecast Agent has issued")
    if len(events):
        upsert_frame(fs, "agent_logs", 1, events, ["event_id"], "ts_epoch",
                     "Alerts, reports, LLM calls, failures, drift events and agent decisions")
    store.set_marker("last_mirror", now.isoformat(timespec="seconds"))
    return {"status": "mirrored", **counts}
