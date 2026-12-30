"""Drift Agent: watches the inputs (data drift) and the outputs (model drift), asks for retraining."""
import numpy as np
import pandas as pd

from agents.context import AgentContext
from features.schema import TARGET_BASE

LIVE_WINDOW_HOURS = 84          # the hourly job sees the last 3-4 days, so judge (and calibrate) on 3.5 days
PSI_FLOOR, PSI_CAP = 0.25, 7.5  # PSI tops out near 8.3 here (all live values in one of ten bins)
MIN_CALIBRATION_WINDOWS = 30
MONITORED = ["temperature_c", "humidity_pct", "wind_speed_kmh", "aqi", "pm2_5", "ozone", "heat_index_c"]


def psi(interior_edges, ref_props, live, eps: float = 1e-4) -> float:
    """Population Stability Index of live values against the reference bin proportions."""
    live = np.asarray(live, float)
    live = live[~np.isnan(live)]
    if len(live) < 20:
        return float("nan")
    counts = np.bincount(np.digitize(live, interior_edges), minlength=len(interior_edges) + 1)
    p = np.clip(counts / counts.sum(), eps, None)
    q = np.clip(np.asarray(ref_props, float), eps, None)
    return float(np.sum((p - q) * np.log(p / q)))


def ks_vs_quantiles(quantiles, live) -> float:
    """KS distance between live data and a reference described by its 1%..99% quantiles."""
    live = np.sort(np.asarray(live, float)[~np.isnan(np.asarray(live, float))])
    if len(live) < 20:
        return float("nan")
    grid = np.linspace(0.01, 0.99, len(quantiles))
    return float(np.max(np.abs(np.searchsorted(live, quantiles, side="right") / len(live) - grid)))


def _windows(d: pd.DataFrame, hours: int, step_hours: int = 48) -> list[pd.DataFrame]:
    """Every `hours`-long slice of the history, one starting every `step_hours`."""
    d = d.sort_values("timestamp")
    ts, first, last = d["timestamp"], d["timestamp"].min(), d["timestamp"].max()
    starts = pd.date_range(first, last - pd.Timedelta(hours=hours), freq=f"{step_hours}h")
    return [d.iloc[ts.searchsorted(s):ts.searchsorted(s + pd.Timedelta(hours=hours))] for s in starts]


def build_reference(df: pd.DataFrame, window_hours: int = LIVE_WINDOW_HOURS) -> dict:
    """What the training data looked like, and how unusual a few days normally get.

    A 3.5-day window never matches a whole year: a cool week alone scores a PSI far above the
    textbook 0.25. So the same score is computed for every 3.5-day window of the training history,
    and the 99th percentile becomes that feature's threshold. 'Drift' then means: more unusual than
    99% of the windows the models were trained on."""
    d = df
    windows = _windows(d, window_hours)
    ref = {}
    for col in MONITORED:
        if col not in d:
            continue
        v = d[col].dropna().to_numpy(float)
        interior = np.unique(np.quantile(v, np.linspace(0.1, 0.9, 9)))
        props = np.bincount(np.digitize(v, interior), minlength=len(interior) + 1) / len(v)
        threshold = PSI_FLOOR
        if len(windows) >= MIN_CALIBRATION_WINDOWS:
            scores = [psi(interior, props, w[col].to_numpy()) for w in windows]
            threshold = float(np.clip(np.nanquantile(scores, 0.99), PSI_FLOOR, PSI_CAP))
        ref[col] = {"psi_threshold": threshold, "edges": interior.tolist(), "props": props.tolist(),
                    "quantiles": np.quantile(v, np.linspace(0.01, 0.99, 99)).tolist()}
    return ref


def _simulate(live: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """A demonstration: hot, dry, polluted air sitting at the edge of everything seen in training."""
    s = live.copy()
    for col, position in {"temperature_c": -1, "heat_index_c": -1, "aqi": -1, "pm2_5": -1, "humidity_pct": 0}.items():
        if col in s and col in reference:
            q = reference[col]["quantiles"]
            step = (q[-1] - q[0]) * 0.1 * (1 if position == -1 else -1)
            s[col] = q[position] + step + 0.1 * (s[col] - s[col].median())
    return s


def data_drift(features: pd.DataFrame, champions: dict | None, cfg, simulate: bool) -> tuple[list[dict], bool, str]:
    reference = (champions or {}).get("drift_reference")
    if not reference:
        return [], False, "no drift reference stored with the champions yet"
    if not all("psi_threshold" in r for r in reference.values()):
        return [], False, "the stored drift reference has no calibrated thresholds; the next training run adds them"
    live = features[features["timestamp"] >= features["timestamp"].max() - pd.Timedelta(hours=cfg.data_window_hours)]
    if simulate:
        live = _simulate(live, reference)
    rows, drifted = [], 0
    for col, ref in reference.items():
        if col not in live:
            continue
        score = psi(ref["edges"], ref["props"], live[col].to_numpy())
        ks = ks_vs_quantiles(ref["quantiles"], live[col].to_numpy())
        flag = bool(score > ref["psi_threshold"]) if not np.isnan(score) else False
        drifted += flag
        rows.append({"kind": "data", "name": col, "score": round(score, 4), "threshold": round(ref["psi_threshold"], 4),
                     "drifted": flag, "detail": f"KS distance {ks:.3f}"})
    detected = drifted >= cfg.min_features_drifted
    return rows, detected, f"{drifted}/{len(rows)} monitored features shifted (need {cfg.min_features_drifted})"


def model_error_limit(naive: float, validation: float | None, ratio: float) -> float:
    """How large the recent error may get before a target counts as degraded.

    Losing to the naive forecast is not enough: in calm, dry weather 'same as yesterday' is almost perfect.
    So the limit is the naive error, but never below the model's normal (validation) error and never above
    `ratio` times it."""
    if validation is None:
        return naive
    return max(validation, min(naive, ratio * validation))


def model_drift(ledger: pd.DataFrame, features: pd.DataFrame, champions: dict | None, cfg) -> tuple[list[dict], bool, str]:
    as_of = features["timestamp"].max()
    d = ledger[(ledger["forecast_for"] <= as_of) &
               (ledger["forecast_for"] > as_of - pd.Timedelta(hours=cfg.model_window_hours))]
    if d.empty:
        return [], False, "no resolved forecasts yet"
    act = features.set_index(["city", "timestamp"])
    rows, degraded, judged = [], 0, 0
    val = (champions or {}).get("validation_rmse", {})
    for t in TARGET_BASE:
        dt = d[d["target"] == t]
        if len(dt) < cfg.min_resolved_per_target or t not in features:
            continue
        actual = act[t].reindex(pd.MultiIndex.from_arrays([dt["city"], dt["forecast_for"]])).to_numpy()
        naive = act[t].reindex(pd.MultiIndex.from_arrays([dt["city"], dt["origin_time"]])).to_numpy()
        ok = ~(np.isnan(actual) | np.isnan(naive))
        if ok.sum() < cfg.min_resolved_per_target:
            continue
        rmse_m = float(np.sqrt(np.mean((dt["value"].to_numpy()[ok] - actual[ok]) ** 2)))
        rmse_n = float(np.sqrt(np.mean((naive[ok] - actual[ok]) ** 2)))
        ref = val.get(t)
        limit = model_error_limit(rmse_n, ref, cfg.model_error_ratio)
        bad = rmse_m > limit
        judged += 1
        degraded += bool(bad)
        rows.append({"kind": "model", "name": t, "score": round(rmse_m, 4),
                     "threshold": round(limit, 4),
                     "drifted": bool(bad),
                     "detail": f"recent RMSE {rmse_m:.3f} | naive {rmse_n:.3f} | validation {ref if ref else 'n/a'}"})
    if judged == 0:
        return [], False, "not enough resolved forecasts to judge (the ledger needs about a day of runs)"
    return rows, degraded >= cfg.min_targets_degraded, \
        f"{degraded}/{judged} targets degraded (need {cfg.min_targets_degraded})"


def drift_node(state: dict, ctx: AgentContext) -> dict:
    now_s = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    features, trace = state["features"], []
    out_rows, reasons = [], []
    for name, fn in (("data", lambda: data_drift(features, ctx.champions, ctx.cfg, ctx.simulate_drift)),
                     ("model", lambda: model_drift(ctx.store.read("forecast_ledger"), features, ctx.champions, ctx.cfg))):
        try:
            rows, detected, summary = fn()
        except Exception as exc:
            ctx.fail("drift", f"{name}_drift_check", exc, "check skipped this run")
            trace.append(ctx.decide("drift", f"{name} drift check failed", str(exc)))
            continue
        for r in rows:
            out_rows.append({**r, "ts": now_s, "run_id": ctx.run_id, "action": "", "simulated": ctx.simulate_drift and name == "data"})
        trace.append(ctx.decide("drift", f"{name} drift {'DETECTED' if detected else 'not detected'}", summary))
        if detected:
            reasons.append(f"{name} drift: {summary}")

    retrain = bool(reasons)
    cooldown = False
    if retrain and not ctx.simulate_drift:
        log = ctx.store.read("drift_log")
        if len(log):
            real = log[(log["kind"] == "action") & (log["action"] == "retrain_dispatched") &
                       (log["simulated"].astype(str).str.lower() != "true")]      # a demo must not block a real one
            if len(real) and (pd.Timestamp.now(tz="UTC") - real["ts"].max()) < pd.Timedelta(hours=ctx.cfg.retrain_cooldown_hours):
                retrain, cooldown = False, True
                trace.append(ctx.decide("drift", "retraining skipped (cooldown)",
                                        f"a drift-triggered run happened within {ctx.cfg.retrain_cooldown_hours}h"))
    if out_rows:
        ctx.store.append("drift_log", out_rows, keep_days=ctx.cfg.state_keep_days)
    return {"drift_reasons": reasons, "retrain_needed": retrain, "cooldown": cooldown, "trace": trace}


def retrain_node(state: dict, ctx: AgentContext) -> dict:
    reason = " | ".join(state.get("drift_reasons", [])) + (" [SIMULATED]" if ctx.simulate_drift else "")
    res = ctx.dispatch(reason)
    status = {"dispatched": "retrain_dispatched"}.get(res["status"], f"retrain_{res['status']}")
    ctx.store.append("drift_log", [{"ts": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                                    "run_id": ctx.run_id, "kind": "action", "name": "retraining", "score": None,
                                    "threshold": None, "drifted": True, "action": status,
                                    "simulated": ctx.simulate_drift, "detail": f"{reason} -> {res['detail']}"}],
                     keep_days=ctx.cfg.state_keep_days)
    if res["status"] == "failed":
        ctx.fail("drift", "retrain_dispatch", res["detail"], "will retry on the next run")
    told = alert_team(ctx, reason, status)
    return {"retrain": res, "trace": [ctx.decide("retrain", status, reason),
                                      ctx.decide("retrain", f"team_alert_{told['status']}", told["detail"])]}


def alert_team(ctx: AgentContext, reason: str, status: str) -> dict:
    """Tell the people behind the project what drifted and what was done about it."""
    log = ctx.store.read("drift_log")
    over = log[(log["run_id"].astype(str) == str(ctx.run_id)) & log["kind"].isin(["data", "model"]) &
               (log["drifted"].astype(str).str.lower() == "true")]
    lines = [f"- {r['kind']} drift, `{r['name']}`: {r['score']:.3f} (limit {r['threshold']:.3f})" for _, r in over.iterrows()]
    title = ("[Simulated] " if ctx.simulate_drift else "") + "Drift detected: extra training requested"
    body = "\n".join([f"The Drift Agent found: {reason}", "", "Above their limit:", *lines, "",
                      f"Action: {status.replace('_', ' ')}. Agent run: {ctx.run_id}."])
    told = ctx.notify(title, body)
    ctx.store.append("drift_log", [{"ts": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                                    "run_id": ctx.run_id, "kind": "team_alert", "name": "github_issue",
                                    "drifted": True, "action": f"team_alert_{told['status']}",
                                    "simulated": ctx.simulate_drift, "detail": told["detail"]}],
                     keep_days=ctx.cfg.state_keep_days)
    if told["status"] == "failed":
        ctx.fail("drift", "team_alert", told["detail"], "the event is still in the drift log and on the dashboard")
    return told
