"""Run the agent graph on a features frame (called by the hourly job after the feature pipeline)."""
import logging
from datetime import datetime, timezone

import pandas as pd

from agents.config import load_agent_config
from agents.context import AgentContext
from agents.dispatch import make_dispatcher, make_notifier
from agents.graph import run_once
from agents.llm import LLMClient, record_missed_failures
from agents.state_store import StateStore

logger = logging.getLogger(__name__)


def run_agents(features: pd.DataFrame, registry=None, state_dir: str = "state", use_llm: bool = True,
               simulate_drift: bool = False, dispatch: bool = False, force_report: bool = False,
               forecaster=None) -> tuple[dict, AgentContext]:
    cfg = load_agent_config()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    store = StateStore(state_dir)
    record_missed_failures(store)
    llm = LLMClient(store, run_id, cfg.llm_models, enabled=use_llm, max_retries=cfg.llm_max_retries,
                    breaker=cfg.llm_circuit_breaker, timeout=cfg.llm_timeout_s)
    ctx = AgentContext(store=store, llm=llm, cfg=cfg, run_id=run_id, forecaster=forecaster,
                       dispatch=make_dispatcher(dispatch), notify=make_notifier(dispatch),
                       simulate_drift=simulate_drift, force_report=force_report)
    if forecaster is None and registry is not None:
        try:
            from training.inference import ChampionForecaster
            ctx.forecaster = ChampionForecaster.load(registry)
        except Exception as exc:
            logger.warning("Could not load the champion models: %s", exc)
            ctx.fail("forecast", "load_champions", exc, "naive forecast will be used")
    if ctx.forecaster is not None:
        ctx.champions = getattr(ctx.forecaster, "info", None)
    final = run_once(ctx, features)
    logger.info("Agents finished: %s | new alerts %d | retrain %s | report %s", final.get("status"),
                len(final.get("new_alerts", [])), (final.get("retrain") or {}).get("status", "no"),
                bool(final.get("report_text")))
    return final, ctx
