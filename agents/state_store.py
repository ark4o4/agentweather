"""Persistent state shared between runs (the 'Forecast Ledger' and every agent log).

Plain CSV files under state/ so they survive between GitHub Actions runs (the workflow commits
them), can be read by the dashboard without any credentials, and can be mirrored to the
Hopsworks Feature Store."""
import json
from datetime import timedelta
from pathlib import Path

import pandas as pd

from features.schema import TARGET_BASE

TABLES = {
    "observations": ["timestamp", "city", *TARGET_BASE],      # what really happened, to score past forecasts
    "forecast_ledger": ["origin_time", "city", "target", "forecast_for", "value", "model_family", "issued_at", "run_id"],
    "alerts": ["alert_id", "city", "hazard", "level", "first_seen", "last_seen", "active", "peak_value",
               "peak_time", "threshold", "text", "text_source", "run_id"],
    "reports": ["report_id", "created_at", "trigger", "text", "text_source", "run_id"],
    "llm_calls": ["ts", "run_id", "agent", "purpose", "model", "status", "attempts", "latency_ms", "prompt",
                  "response", "error"],
    "failures": ["ts", "run_id", "agent", "component", "error", "recovery"],
    "drift_log": ["ts", "run_id", "kind", "name", "score", "threshold", "drifted", "action", "simulated", "detail"],
    "decisions": ["ts", "run_id", "node", "decision", "detail"],
    "runs": ["run_id", "started", "finished", "status", "as_of", "new_alerts", "active_alerts", "retrain",
             "report_written", "llm_calls", "llm_failures", "ledger_rows"],
}
KEYS = {"observations": ["timestamp", "city"], "forecast_ledger": ["origin_time", "city", "target"], "alerts": ["alert_id"], "reports": ["report_id"],
        "runs": ["run_id"]}
TIME_COLS = {"observations": ["timestamp"],
             "forecast_ledger": ["origin_time", "forecast_for", "issued_at"],
             "alerts": ["first_seen", "last_seen", "peak_time"], "reports": ["created_at"],
             "llm_calls": ["ts"], "failures": ["ts"], "drift_log": ["ts"], "decisions": ["ts"],
             "runs": ["started", "finished", "as_of"]}


class StateStore:
    def __init__(self, root: str | Path = "state"):
        self.root = Path(root)
        self.session: dict[str, list[dict]] = {t: [] for t in TABLES}   # rows added during this run

    def _path(self, table: str) -> Path:
        return self.root / f"{table}.csv"

    def read(self, table: str) -> pd.DataFrame:
        p = self._path(table)
        if not p.exists() or p.stat().st_size == 0:
            return pd.DataFrame(columns=TABLES[table])
        df = pd.read_csv(p)
        for c in TIME_COLS.get(table, []):
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce", format="ISO8601")   # rows may mix "T" and " "
        return df

    def write(self, table: str, df: pd.DataFrame) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        df = df.reindex(columns=TABLES[table])
        df.to_csv(self._path(table), index=False)

    def append(self, table: str, rows, keep_days: int | None = None) -> pd.DataFrame:
        new = pd.DataFrame(rows).reindex(columns=TABLES[table])
        if new.empty:
            return self.read(table)
        for r in new.to_dict("records"):
            self.session[table].append(r)
        cur = self.read(table)
        for c in TIME_COLS.get(table, []):
            new[c] = pd.to_datetime(new[c], utc=True, errors="coerce")
        parts = [d.dropna(axis=1, how="all") for d in (cur, new) if len(d)]
        both = pd.concat(parts, ignore_index=True).reindex(columns=TABLES[table])
        if table in KEYS:
            both = both.drop_duplicates(KEYS[table], keep="last")
        if keep_days and TIME_COLS.get(table):
            col = TIME_COLS[table][0] if table != "forecast_ledger" else "origin_time"
            newest = both[col].max()              # relative to the data itself, never the wall clock
            if pd.notna(newest):
                both = both[both[col].isna() | (both[col] >= newest - timedelta(days=keep_days))]
        self.write(table, both)
        return both

    def upsert(self, table: str, df: pd.DataFrame) -> None:
        """Replace the stored rows that share a key with `df` (used for alert status updates)."""
        self.write(table, df)

    # -- marker used to throttle the mirror to the Feature Store
    def marker(self, name: str, default=None):
        p = self.root / "markers.json"
        return json.loads(p.read_text()).get(name, default) if p.exists() else default

    def set_marker(self, name: str, value) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.root / "markers.json"
        data = json.loads(p.read_text()) if p.exists() else {}
        data[name] = value
        p.write_text(json.dumps(data, indent=2))
