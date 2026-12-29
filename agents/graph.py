"""The LangGraph graph: one shared state, four agents, every routing decision visible as an edge.

    forecast -> alert -> drift -> [retrain?] -> report_gate -> [report?] -> END
"""
import operator
from datetime import datetime, timezone
from functools import partial
from typing import Annotated, Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from agents.alert_agent import alert_node
from agents.context import AgentContext
from agents.drift_agent import drift_node, retrain_node
from agents.forecast_agent import forecast_node
from agents.report_agent import gate_node, report_node


class AgentState(TypedDict, total=False):
    features: Any                       # latest engineered features (DataFrame)
    as_of: Any                          # newest observation time
    n_forecasts: int
    active_alerts: list
    new_alerts: list
    drift_reasons: list
    retrain_needed: bool
    retrain: dict
    do_report: bool
    report_trigger: str
    report_text: str
    trace: Annotated[list, operator.add]    # every node appends its decisions here


def route_after_drift(state: dict) -> str:
    return "retrain" if state.get("retrain_needed") else "report_gate"


def route_after_gate(state: dict) -> str:
    return "report" if state.get("do_report") else END


def build_graph(ctx: AgentContext):
    g = StateGraph(AgentState)
    g.add_node("forecast", partial(forecast_node, ctx=ctx))
    g.add_node("alert", partial(alert_node, ctx=ctx))
    g.add_node("drift", partial(drift_node, ctx=ctx))
    g.add_node("retrain", partial(retrain_node, ctx=ctx))
    g.add_node("report_gate", partial(gate_node, ctx=ctx))
    g.add_node("report", partial(report_node, ctx=ctx))
    g.add_edge(START, "forecast")
    g.add_edge("forecast", "alert")
    g.add_edge("alert", "drift")
    g.add_conditional_edges("drift", route_after_drift, {"retrain": "retrain", "report_gate": "report_gate"})
    g.add_edge("retrain", "report_gate")
    g.add_conditional_edges("report_gate", route_after_gate, {"report": "report", END: END})
    g.add_edge("report", END)
    return g.compile()


def run_once(ctx: AgentContext, features: pd.DataFrame) -> dict:
    started = datetime.now(timezone.utc)
    graph = build_graph(ctx)
    try:
        final = graph.invoke({"features": features, "trace": []})
        status = "ok"
    except Exception as exc:                         # a crashed agent must still leave a trace
        ctx.fail("graph", "run", exc, "run aborted; state from earlier runs is untouched")
        final, status = {"trace": []}, f"error: {exc}"
    llm_failures = len(ctx.store.session["failures"])
    ctx.store.append("runs", [{
        "run_id": ctx.run_id, "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": status,
        "as_of": str(final.get("as_of", "")), "new_alerts": len(final.get("new_alerts", [])),
        "active_alerts": len(final.get("active_alerts", [])), "retrain": (final.get("retrain") or {}).get("status", ""),
        "report_written": bool(final.get("report_text")), "llm_calls": ctx.llm.calls, "llm_failures": llm_failures,
        "ledger_rows": final.get("n_forecasts", 0)}], keep_days=ctx.cfg.state_keep_days)
    final["status"] = status
    return final


def mermaid() -> str:
    """The graph as a Mermaid diagram (written to docs/agent_graph.md for the report and dashboard)."""
    class _Dummy:
        pass
    ctx = AgentContext(store=None, llm=None, cfg=None, run_id="diagram")   # type: ignore[arg-type]
    return build_graph(ctx).get_graph().draw_mermaid()
