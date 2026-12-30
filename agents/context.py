from dataclasses import dataclass, field
from typing import Callable

from agents.config import AgentConfig
from agents.llm import LLMClient
from agents.state_store import StateStore


@dataclass
class AgentContext:
    store: StateStore
    llm: LLMClient
    cfg: AgentConfig
    run_id: str
    forecaster: object | None = None            # ChampionForecaster (or anything with .predict and .champions)
    champions: dict | None = None               # champions.json document (validation errors, drift reference)
    dispatch: Callable[[str], dict] = field(default=lambda reason: {"status": "dry_run", "detail": reason})
    notify: Callable[[str, str], dict] = field(default=lambda title, body: {"status": "dry_run", "detail": title})
    simulate_drift: bool = False
    force_report: bool = False

    def decide(self, node: str, decision: str, detail: str = "") -> dict:
        """Log a decision to the trace (written to the decisions table) and return it for the graph state."""
        import pandas as pd
        row = {"ts": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "run_id": self.run_id,
               "node": node, "decision": decision, "detail": detail[:500]}
        self.store.append("decisions", [row], keep_days=self.cfg.state_keep_days)
        return row

    def fail(self, agent: str, component: str, error, recovery: str) -> None:
        import pandas as pd
        self.store.append("failures", [{"ts": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                                        "run_id": self.run_id, "agent": agent, "component": component,
                                        "error": str(error)[:500], "recovery": recovery}],
                          keep_days=self.cfg.state_keep_days)
