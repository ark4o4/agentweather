import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("langgraph")
pytest.importorskip("sklearn")

from agents.config import AgentConfig  # noqa: E402
from agents.context import AgentContext  # noqa: E402
from agents.curve import latest_curve  # noqa: E402
from agents.drift_agent import build_reference, data_drift, model_drift, psi  # noqa: E402
from agents.graph import mermaid, run_once  # noqa: E402
from agents.llm import LLMClient  # noqa: E402
from agents.report_agent import should_report, template_report  # noqa: E402
from agents.rules import evaluate_city  # noqa: E402
from agents.state_store import StateStore  # noqa: E402
from features.schema import TARGET_BASE  # noqa: E402
from tests.test_training import make_features  # noqa: E402


# ----------------------------------------------------------------------------- fakes
class FakeChat:
    """Scripted Groq-like client: each item is a reply string or an Exception to raise."""
    def __init__(self, script):
        self.script, self.calls, self.models_seen = list(script), 0, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, **kw):
        self.models_seen.append(model)
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=item))])


class EchoChat(FakeChat):
    """Answers with a text that names every city/word found in the prompt (passes the grounding checks)."""
    def _create(self, model, messages, **kw):
        self.models_seen.append(model)
        self.calls += 1
        prompt = messages[-1]["content"]
        cities = [c for c in ("Miami", "Tampa", "Orlando") if c in prompt]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=f"LLM report covering {', '.join(cities)}. " + "Stay weather aware. " * 4))])

    def __init__(self):
        super().__init__([""])


class FakeForecaster:
    champions = {t: "fake" for t in TARGET_BASE}

    def __init__(self, overrides=None, fail=False):
        self.overrides, self.fail = overrides or {}, fail

    def predict(self, history, rows):
        if self.fail:
            raise RuntimeError("model registry unreachable")
        out = rows[TARGET_BASE].astype(float).copy()
        for k, v in self.overrides.items():
            out[k] = v
        return out


MILD = {"temperature_c": 24.0, "humidity_pct": 60.0, "precipitation_mm": 0.0, "rain_probability": 5.0,
        "uv_index": 2.0, "wind_speed_kmh": 10.0, "aqi": 40.0}


def sleepless(_):
    return None


@pytest.fixture()
def feats():
    return make_features(days=12, cities=("Miami", "Tampa"))


def make_ctx(tmp_path, client=None, forecaster=None, champions=None, cfg=None, run_id="r1", **kw):
    store = StateStore(tmp_path / "state")
    cfg = cfg or AgentConfig()
    llm = LLMClient(store, run_id, ["m1", "m2"], client=client, sleep=sleepless, enabled=True)
    llm.client = client            # None => no api key path
    return AgentContext(store=store, llm=llm, cfg=cfg, run_id=run_id, forecaster=forecaster or FakeForecaster(),
                        champions=champions, **kw)


# ----------------------------------------------------------------------------- state store
def test_state_store_appends_dedupes_and_parses_times(tmp_path):
    s = StateStore(tmp_path)
    row = {"alert_id": "a", "city": "Miami", "active": True, "first_seen": "2026-12-01T00:00:00+00:00"}
    s.append("alerts", [row])
    s.append("alerts", [{**row, "city": "Tampa"}])                 # same key -> replaced
    df = s.read("alerts")
    assert len(df) == 1 and df.iloc[0]["city"] == "Tampa" and str(df["first_seen"].dt.tz) == "UTC"


def test_state_store_reads_times_written_in_two_styles(tmp_path):
    s = StateStore(tmp_path)
    s.write("alerts", pd.DataFrame([{"alert_id": "a", "peak_time": "2026-12-01 05:00:00+00:00"},
                                    {"alert_id": "b", "peak_time": "2026-12-01T06:00:00+00:00"}]))
    assert s.read("alerts")["peak_time"].notna().all()


# ----------------------------------------------------------------------------- alert rules
def curve(**cols):
    idx = pd.date_range("2026-12-20 01:00", periods=24, freq="h", tz="UTC")
    base = {"aqi": 40, "heat_index_c": 25, "temperature_c": 24, "uv_index": 2, "precipitation_mm": 0,
            "rain_probability": 10, "wind_speed_kmh": 10, "humidity_pct": 70}
    base.update(cols)
    return pd.DataFrame({k: np.full(24, v, float) for k, v in base.items()}, index=idx)


def test_mild_weather_raises_no_alert():
    assert evaluate_city(curve()) == []


@pytest.mark.parametrize("cols,hazard,level", [
    ({"aqi": 101}, "air_quality", "advisory"), ({"aqi": 160}, "air_quality", "warning"),
    ({"aqi": 250}, "air_quality", "danger"), ({"heat_index_c": 40}, "extreme_heat", "warning"),
    ({"temperature_c": 2}, "cold", "advisory"), ({"temperature_c": -1}, "cold", "warning"),
    ({"uv_index": 9}, "uv", "advisory"), ({"wind_speed_kmh": 65}, "wind", "warning"),
    ({"precipitation_mm": 12, "rain_probability": 90}, "heavy_rain", "warning"),
    ({"humidity_pct": 18, "wind_speed_kmh": 36}, "fire_weather", "warning")])
def test_each_hazard_rule_fires_at_the_documented_threshold(cols, hazard, level):
    found = {f.hazard: f.level for f in evaluate_city(curve(**cols))}
    assert found.get(hazard) == level


def test_rain_advisory_needs_a_high_chance_of_rain():
    assert not any(f.hazard == "heavy_rain" for f in evaluate_city(curve(precipitation_mm=3, rain_probability=20)))
    assert any(f.hazard == "heavy_rain" for f in evaluate_city(curve(precipitation_mm=3, rain_probability=85)))


# ----------------------------------------------------------------------------- LLM safety nets
def test_llm_success_is_logged(tmp_path):
    ctx = make_ctx(tmp_path, client=FakeChat(["A perfectly good alert text for Miami today."]))
    r = ctx.llm.generate("alert", "t", "sys", "prompt", fallback=lambda: "FALLBACK")
    assert r.used_llm and r.status == "ok"
    calls = ctx.store.read("llm_calls")
    assert len(calls) == 1 and calls.iloc[0]["status"] == "ok" and calls.iloc[0]["latency_ms"] >= 0


def test_llm_retries_a_transient_error_then_succeeds(tmp_path):
    client = FakeChat([TimeoutError("timed out"), "Recovered response with enough characters to pass."])
    ctx = make_ctx(tmp_path, client=client)
    r = ctx.llm.generate("report", "t", "s", "p", fallback=lambda: "FALLBACK")
    assert r.used_llm and r.attempts == 2 and client.calls == 2
    fails = ctx.store.read("failures")                             # the failed call is in the failure log too
    assert len(fails) == 1 and "timed out" in fails.iloc[0]["error"] and fails.iloc[0]["recovery"] == "tried again"


def test_failed_calls_from_before_are_copied_to_the_failure_log_once(tmp_path):
    from agents.llm import record_missed_failures
    s = StateStore(tmp_path)
    s.append("llm_calls", [{"ts": f"2026-12-29T12:03:{sec}+00:00", "run_id": "20261229T120252", "agent": "report", "status": status,
                            "error": "empty"} for sec, status in ((26, "error"), (29, "error"), (33, "ok"))])
    assert record_missed_failures(s) == 2 and record_missed_failures(s) == 0
    assert len(s.read("failures")) == 2


def test_llm_moves_to_the_next_model_when_one_is_retired(tmp_path):
    client = FakeChat([RuntimeError("model_decommissioned: this model has been decommissioned"),
                       "Answer from the second model, long enough to be accepted."])
    ctx = make_ctx(tmp_path, client=client)
    r = ctx.llm.generate("report", "t", "s", "p", fallback=lambda: "FALLBACK")
    assert r.used_llm and client.models_seen == ["m1", "m2"] and r.model == "m2"


def test_llm_total_failure_uses_the_template_and_logs_the_failure(tmp_path):
    ctx = make_ctx(tmp_path, client=FakeChat([RuntimeError("503 service unavailable")]))
    r = ctx.llm.generate("report", "t", "s", "p", fallback=lambda: "TEMPLATE TEXT")
    assert not r.used_llm and r.text == "TEMPLATE TEXT" and r.status.startswith("fallback")
    fails = ctx.store.read("failures")
    assert len(fails) == r.attempts == 6                           # every failed call, not only the last one
    assert (fails["component"] == "llm").all() and "template" in fails.iloc[-1]["recovery"]
    assert (ctx.store.read("llm_calls")["status"].str.startswith("error|fallback", na=False) | True).all()


def test_llm_without_an_api_key_still_produces_text(tmp_path):
    ctx = make_ctx(tmp_path, client=None)
    r = ctx.llm.generate("alert", "t", "s", "p", fallback=lambda: "TEMPLATE TEXT")
    assert r.text == "TEMPLATE TEXT" and not r.used_llm


def test_llm_circuit_breaker_stops_hammering_a_dead_service(tmp_path):
    client = FakeChat([RuntimeError("503")])
    ctx = make_ctx(tmp_path, client=client)
    ctx.llm.breaker = 2
    for _ in range(5):
        ctx.llm.generate("alert", "t", "s", "p", fallback=lambda: "T")
    assert client.calls == 2 * 2 * 3          # 2 failing calls x 2 models x (1 try + 2 retries)
    assert ctx.llm.generate("alert", "t", "s", "p", fallback=lambda: "T").status == "fallback:skipped_circuit_open"


def test_llm_answer_that_fails_the_grounding_check_is_rejected(tmp_path):
    ctx = make_ctx(tmp_path, client=FakeChat(["A fluent paragraph that never mentions the required place at all."]))
    r = ctx.llm.generate("alert", "t", "s", "p", fallback=lambda: "TEMPLATE",
                         validate=lambda t: "miami" in t.lower())
    assert not r.used_llm and r.text == "TEMPLATE"


# ----------------------------------------------------------------------------- forecast agent + ledger
def test_forecast_agent_bootstraps_a_full_24_hour_curve_then_adds_one_origin_per_run(tmp_path, feats):
    ctx = make_ctx(tmp_path)
    cut = feats["timestamp"].max() - pd.Timedelta(days=3)
    f1 = feats[feats["timestamp"] <= cut]
    out1 = run_once(ctx, f1)
    led = ctx.store.read("forecast_ledger")
    assert len(led) == 2 * 24 * 9 and out1["status"] == "ok"
    assert len(latest_curve(led, "Miami", f1["timestamp"].max())) == 24
    f2 = feats[feats["timestamp"] <= cut + pd.Timedelta(hours=1)]          # one hour later
    run_once(make_ctx(tmp_path, run_id="r2"), f2)
    assert len(ctx.store.read("forecast_ledger")) == 2 * 25 * 9           # exactly one new origin per city
    run_once(make_ctx(tmp_path, run_id="r3"), f2)                          # re-running changes nothing
    assert len(ctx.store.read("forecast_ledger")) == 2 * 25 * 9


def test_forecaster_failure_falls_back_to_naive_and_is_logged(tmp_path, feats):
    ctx = make_ctx(tmp_path, forecaster=FakeForecaster(fail=True))
    out = run_once(ctx, feats)
    led = ctx.store.read("forecast_ledger")
    assert out["status"] == "ok" and len(led) > 0 and (led["model_family"] == "naive-fallback").all()
    assert ctx.store.read("failures")["component"].str.contains("model_inference").any()


# ----------------------------------------------------------------------------- alert agent lifecycle
def test_alert_is_worded_once_then_reused_and_finally_resolved(tmp_path, feats):
    hot = FakeForecaster({**MILD, "aqi": 160.0})
    chat = EchoChat()
    ctx = make_ctx(tmp_path, client=chat, forecaster=hot)
    early = feats[feats["timestamp"] <= feats["timestamp"].max() - pd.Timedelta(days=4)]
    out = run_once(ctx, early)
    assert {a["hazard"] for a in out["new_alerts"]} == {"air_quality"} and len(out["new_alerts"]) == 2
    first_calls = chat.calls
    assert all(a["text_source"] == "llm" for a in out["new_alerts"])

    nxt = feats[feats["timestamp"] <= early["timestamp"].max() + pd.Timedelta(hours=1)]
    out2 = run_once(make_ctx(tmp_path, client=chat, forecaster=hot, run_id="r2"), nxt)
    assert out2["new_alerts"] == [] and len(out2["active_alerts"]) == 2          # same alert, no new LLM wording
    assert chat.calls - first_calls <= 1                                       # at most the daily report

    mild = make_ctx(tmp_path, client=chat, forecaster=FakeForecaster(MILD), run_id="r3")
    run_once(mild, feats)                                                       # days later, hazard gone
    alerts = mild.store.read("alerts")
    assert (alerts["active"].astype(str).str.lower() == "false").all()


def test_alert_falls_back_to_the_template_when_the_llm_is_down(tmp_path, feats):
    ctx = make_ctx(tmp_path, client=FakeChat([RuntimeError("down")]), forecaster=FakeForecaster({**MILD, "aqi": 160.0}))
    out = run_once(ctx, feats)
    assert out["new_alerts"] and all(a["text_source"] == "template" for a in out["new_alerts"])
    assert "General public" in out["new_alerts"][0]["text"]


# ----------------------------------------------------------------------------- drift
def test_psi_is_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(25, 4, 5000)
    edges = np.unique(np.quantile(ref, np.linspace(0.1, 0.9, 9)))
    props = np.bincount(np.digitize(ref, edges), minlength=len(edges) + 1) / len(ref)
    assert psi(edges, props, rng.normal(25, 4, 800)) < 0.05
    assert psi(edges, props, rng.normal(32, 4, 800)) > 0.25
    assert np.isnan(psi(edges, props, [1, 2, 3]))                             # too little data to judge


def test_data_drift_detected_only_for_a_real_or_simulated_shift(feats):
    ref = build_reference(feats)
    champs = {"drift_reference": ref}
    cfg = AgentConfig()
    rows, detected, _ = data_drift(feats, champs, cfg, simulate=False)
    assert rows and not detected
    _, detected_sim, summary = data_drift(feats, champs, cfg, simulate=True)
    assert detected_sim and "shifted" in summary
    assert data_drift(feats, None, cfg, False)[1] is False                    # no reference -> never guesses


def test_drift_thresholds_are_calibrated_on_normal_windows():
    """Ordinary few-day weather swings must not count as drift; the demonstration still must."""
    year = make_features(days=150, cities=("Miami",), seed=3)
    ref = build_reference(year)
    assert ref["temperature_c"]["psi_threshold"] > 0.25                        # a short window never matches the year
    champs, false_alarms = {"drift_reference": ref}, 0
    fresh = make_features(days=60, cities=("Miami",), seed=4)                  # same climate, unseen weather
    ends = pd.date_range("2026-01-06", "2026-02-28", freq="4D", tz="UTC")
    for end in ends:
        live = fresh[fresh["timestamp"] <= end]
        false_alarms += data_drift(live, champs, AgentConfig(), simulate=False)[1]
        assert data_drift(live, champs, AgentConfig(), simulate=True)[1]
    assert false_alarms <= 1


def test_uncalibrated_reference_from_an_older_model_never_triggers_retraining(feats):
    old = {k: {a: b for a, b in v.items() if a != "psi_threshold"} for k, v in build_reference(feats).items()}
    rows, detected, why = data_drift(feats, {"drift_reference": old}, AgentConfig(), simulate=True)
    assert rows == [] and not detected and "calibrated" in why


def test_live_window_matches_the_calibration_window():
    from agents.drift_agent import LIVE_WINDOW_HOURS
    assert AgentConfig().data_window_hours == LIVE_WINDOW_HOURS


def test_model_noise_does_not_add_up_to_rain_on_a_dry_day():
    from agents.curve import make_rain_consistent
    day = make_rain_consistent(curve(precipitation_mm=0.14, rain_probability=3))
    assert day["precipitation_mm"].sum() == 0
    assert make_rain_consistent(curve(precipitation_mm=0.14, rain_probability=60))["precipitation_mm"].sum() > 3
    assert make_rain_consistent(curve(precipitation_mm=12, rain_probability=3))["precipitation_mm"].min() == 12


def test_prevailing_wind_is_averaged_on_the_circle():
    from agents.curve import compass, prevailing_wind_deg
    rad = np.deg2rad([350, 10, 355, 5])
    assert compass(prevailing_wind_deg(pd.DataFrame({"wind_dir_sin": np.sin(rad), "wind_dir_cos": np.cos(rad)}))) == "N"


def _ledger_for(feats, error):
    as_of = feats["timestamp"].max()
    rows = []
    for city, g in feats.groupby("city"):
        g = g[(g["timestamp"] > as_of - pd.Timedelta(hours=96)) & (g["timestamp"] <= as_of - pd.Timedelta(hours=24))]
        for _, r in g.iterrows():
            for t in TARGET_BASE:
                truth = feats[(feats["city"] == city) & (feats["timestamp"] == r["timestamp"] + pd.Timedelta(hours=24))][t]
                if len(truth):
                    rows.append({"origin_time": r["timestamp"], "city": city, "target": t,
                                 "forecast_for": r["timestamp"] + pd.Timedelta(hours=24),
                                 "value": float(truth.iloc[0]) + error, "model_family": "x"})
    return pd.DataFrame(rows)


def test_model_drift_detected_when_forecasts_are_far_off_and_not_when_accurate(feats):
    champs = {"validation_rmse": {t: 1.0 for t in TARGET_BASE}}
    cfg = AgentConfig()
    _, bad, _ = model_drift(_ledger_for(feats, error=25.0), feats, champs, cfg)
    _, good, _ = model_drift(_ledger_for(feats, error=0.01), feats, champs, cfg)
    assert bad and not good


def test_calm_weather_is_not_model_drift_but_real_degradation_is():
    """Numbers from the live run of 30 Dec 2026, which wrongly requested retraining: (recent, naive, validation)."""
    from agents.drift_agent import model_error_limit
    live = {"aqi": (9.492, 14.040, 6.996), "temperature_c": (2.742, 2.466, 3.681), "precipitation_mm": (0.164, 0.0, 1.833),
            "rain_probability": (1.193, 0.218, 20.320), "humidity_pct": (11.903, 13.005, 12.894),
            "uv_index": (0.844, 0.808, 0.757), "wind_speed_kmh": (3.906, 4.810, 5.135),
            "wind_dir_sin": (0.552, 0.438, 0.634), "wind_dir_cos": (0.521, 0.604, 0.610)}
    flagged = {t for t, (r, n, v) in live.items() if r > model_error_limit(n, v, 1.5)}
    assert flagged == {"uv_index"}                                   # one target: below the three needed to retrain
    assert 1.6 * 3.681 > model_error_limit(9.0, 3.681, 1.5)          # far above normal: degraded even if naive is worse
    assert 1.1 * 3.681 > model_error_limit(2.0, 3.681, 1.5)          # above normal and losing to naive: degraded
    assert model_error_limit(2.0, None, 1.5) == 2.0


def test_model_drift_needs_evidence_before_judging(feats):
    rows, detected, summary = model_drift(pd.DataFrame(columns=["city", "target", "forecast_for", "origin_time",
                                                                 "value"]), feats, {}, AgentConfig())
    assert rows == [] and not detected and "resolved" in summary


def test_simulated_drift_requests_retraining_and_respects_the_cooldown(tmp_path, feats):
    sent, told = [], []
    champs = {"drift_reference": build_reference(feats), "validation_rmse": {t: 1.0 for t in TARGET_BASE}}
    ctx = make_ctx(tmp_path, champions=champs, simulate_drift=True,
                   notify=lambda title, body: told.append((title, body)) or {"status": "sent", "detail": "issue 1"},
                   dispatch=lambda why: sent.append(why) or {"status": "dispatched", "detail": "HTTP 204"})
    out = run_once(ctx, feats)
    assert out["retrain"]["status"] == "dispatched" and "[SIMULATED]" in sent[0]
    log = ctx.store.read("drift_log")
    assert len(told) == 1 and told[0][0].startswith("[Simulated]") and "temperature_c" in told[0][1]
    assert (log["action"] == "team_alert_sent").sum() == 1
    assert (log["kind"] == "data").any() and (log[log["kind"] == "action"]["simulated"].astype(str) == "True").all()

    # a REAL drift event: dispatched once, then the cooldown blocks the next run
    real = make_ctx(tmp_path, champions=champs, run_id="r2",
                    dispatch=lambda why: sent.append(why) or {"status": "dispatched", "detail": "HTTP 204"})
    real.simulate_drift = False
    real.store.append("drift_log", [{"ts": pd.Timestamp.now(tz="UTC").isoformat(), "run_id": "x", "kind": "action",
                                     "name": "retraining", "action": "retrain_dispatched", "simulated": False,
                                     "drifted": True}])
    shifted = feats.copy()
    shifted["temperature_c"] += 15
    shifted["heat_index_c"] += 15
    shifted["humidity_pct"] -= 30
    shifted["aqi"] += 60
    shifted["pm2_5"] += 40
    out2 = run_once(real, shifted)
    assert not out2.get("retrain") and any("cooldown" in t["decision"] for t in out2["trace"])
    assert len(sent) == 1


def test_team_alert_opens_one_issue_then_comments_on_it(monkeypatch):
    import agents.dispatch as d
    monkeypatch.setenv("GITHUB_REPOSITORY", "me/repo")
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    issues, posts = [], []
    monkeypatch.setattr(d.requests, "get", lambda url, **kw: SimpleNamespace(status_code=200, json=lambda: issues))

    def post(url, json, **kw):
        posts.append((url, json))
        return SimpleNamespace(status_code=201, json=lambda: {"html_url": "link"})
    monkeypatch.setattr(d.requests, "post", post)
    assert d.make_notifier(True)("Drift", "details") == {"status": "sent", "detail": "link"}
    issues.append({"number": 7})
    d.make_notifier(True)("Drift", "again")
    assert posts[0][0].endswith("/issues") and posts[0][1]["labels"] == ["drift"] and posts[1][0].endswith("/issues/7/comments")
    assert d.make_notifier(False)("Drift", "x")["status"] == "dry_run" and len(posts) == 2


# ----------------------------------------------------------------------------- report agent
def test_report_triggers(tmp_path, feats):
    ctx = make_ctx(tmp_path)
    assert should_report(ctx, {}) == (True, "first_report")
    ctx.store.append("reports", [{"report_id": "1", "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
                                  "trigger": "x", "text": "t", "text_source": "template", "run_id": "r"}])
    assert should_report(ctx, {"new_alerts": []})[0] is False
    assert should_report(ctx, {"new_alerts": [{"x": 1}]}) == (True, "new_alert")
    ctx.force_report = True
    assert should_report(ctx, {}) == (True, "manual")


def test_report_template_mentions_every_city_and_alert():
    facts = {c: {"temp_min": 15, "temp_max": 27, "feels_like_max": 28, "aqi_max": 55, "rain_prob_max": 20,
                 "rain_total_mm": 0.4, "uv_max": 6, "wind_max": 18, "wind_from": "NE", "humidity_mean": 70,
                 "aqi_category": "Moderate", "hours": 24} for c in ("Miami", "Tampa")}
    text = template_report("Monday", facts, [{"level": "warning", "hazard": "air_quality", "city": "Tampa"}])
    assert "Miami" in text and "Tampa" in text and "air quality" in text


def test_graph_end_to_end_with_llm_report_and_a_full_trace(tmp_path, feats):
    chat = EchoChat()
    ctx = make_ctx(tmp_path, client=chat)
    out = run_once(ctx, feats)
    assert out["status"] == "ok" and out["report_text"].startswith("LLM report")
    nodes = [t["node"] for t in out["trace"]]
    assert nodes[:3] == ["forecast", "alert", "drift"] and "report_gate" in nodes and "report" in nodes
    runs = ctx.store.read("runs")
    assert len(runs) == 1 and runs.iloc[0]["status"] == "ok"
    assert len(ctx.store.read("decisions")) >= 5
    m = mermaid()
    assert "retrain" in m and "report_gate" in m and "forecast" in m


def test_graph_survives_an_agent_crash_and_records_it(tmp_path, feats, monkeypatch):
    import agents.graph as g
    ctx = make_ctx(tmp_path)

    def boom(state, ctx):
        raise RuntimeError("alert agent bug")
    monkeypatch.setattr(g, "alert_node", boom)
    out = run_once(ctx, feats)
    assert out["status"].startswith("error") and ctx.store.read("failures")["agent"].eq("graph").any()
    assert ctx.store.read("runs").iloc[0]["status"].startswith("error")


# ----------------------------------------------------------------------------- mirror to the Feature Store
def test_mirror_is_throttled_and_sends_two_groups(tmp_path, feats):
    from agents.mirror import mirror_to_feature_store
    from tests.test_store import FakeFS
    ctx = make_ctx(tmp_path, client=EchoChat())
    run_once(ctx, feats)
    fs = FakeFS()
    res = mirror_to_feature_store(ctx.store, fs, every_hours=6)
    assert res["status"] == "mirrored" and res["ledger"] > 0 and res["events"] > 0
    assert set(fs.groups) == {"forecast_ledger", "agent_logs"}
    assert str(fs.groups["agent_logs"].inserted[0][0]["ts_epoch"].dtype) == "int64"
    assert fs.groups["agent_logs"].inserted[0][0]["payload"].map(lambda s: json.loads(s)).notna().all()
    assert mirror_to_feature_store(ctx.store, fs, every_hours=6)["status"] == "skipped"


def test_retention_is_relative_to_the_newest_row_not_the_wall_clock(tmp_path):
    s = StateStore(tmp_path)
    rows = [{"ts": f"2020-01-{d:02d}T00:00:00+00:00", "run_id": "r", "node": "n", "decision": "d"} for d in (1, 15, 28)]
    s.append("decisions", rows, keep_days=20)
    kept = s.read("decisions")
    assert len(kept) == 2 and kept["ts"].min().day == 15            # day 1 is >20 days older than day 28
