"""The dashboard must open with no data, and show real agent output correctly."""
import pandas as pd
import pytest

pytest.importorskip("langgraph")

from agents.drift_agent import build_reference  # noqa: E402
from agents.graph import run_once  # noqa: E402
from app import data as D  # noqa: E402
from features.config import ROOT  # noqa: E402
from tests.test_agents import FakeChat, FakeForecaster, make_ctx  # noqa: E402
from tests.test_training import make_features  # noqa: E402


@pytest.fixture(scope="module")
def state_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dash")
    feats = make_features(days=12, cities=("Miami", "Tampa"))
    champs = {"drift_reference": build_reference(feats)}
    last = feats["timestamp"].max()
    for i, h in enumerate((48, 41, 24, 0)):                       # irregular gaps, like GitHub's schedule
        f = feats[feats["timestamp"] <= last - pd.Timedelta(hours=h)]
        ctx = make_ctx(tmp, client=FakeChat([RuntimeError("503 down")]), champions=champs, run_id=f"r{i}",
                       forecaster=FakeForecaster({"aqi": 160.0}))
        run_once(ctx, f)
    return tmp / "state"


def test_scored_forecasts_use_the_right_hours(state_dir):
    state = D.load_state(state_dir)
    s = D.scored_forecasts(state)
    t = s[s["target"] == "temperature_c"]
    # the fake forecaster repeats the current temperature, so it must equal the naive forecast exactly
    assert len(t) > 40 and (t["value"] - t["naive"]).abs().max() < 1e-6
    obs = state["observations"].set_index(["timestamp", "city"])["temperature_c"]
    r = t.iloc[-1]
    assert r["actual"] == pytest.approx(obs[(r["forecast_for"], r["city"])])
    acc = D.accuracy_table(s).set_index("Metric")
    assert acc.loc["Temperature", "Better than naive?"] == "Same"
    assert acc.loc["Air quality index", "Better than naive?"] == "No"


def test_drift_tab_keeps_real_data_scores_after_a_simulated_run():
    row = {"ts": pd.Timestamp("2026-12-30", tz="UTC"), "simulated": False}
    later = {"ts": pd.Timestamp("2026-12-31", tz="UTC"), "run_id": "demo"}
    log = pd.DataFrame([{**row, "run_id": "a", "kind": "data"}, {**row, "run_id": "a", "kind": "model"},
                        {**later, "kind": "data", "simulated": True}, {**later, "kind": "model", "simulated": False}])
    got = D.latest_drift({"drift_log": log})
    assert sorted(zip(got["kind"], got["run_id"])) == [("data", "a"), ("model", "demo")]


def test_curve_is_complete_even_when_runs_are_hours_apart(state_dir):
    state = D.load_state(state_dir)
    assert len(D.next_24h(state, "Miami")) == 24


@pytest.mark.parametrize("empty", [True, False])
def test_dashboard_renders_without_errors(state_dir, tmp_path, monkeypatch, empty):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setattr(D, "STATE_DIR", tmp_path if empty else state_dir)
    monkeypatch.setattr(D.load_state, "__defaults__", (tmp_path if empty else state_dir,))
    import streamlit as st
    st.cache_data.clear()
    at = testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    if not empty:                                                 # explanations appear once training wrote them
        for name, extra in {"shap_importance": {"mean_abs_shap": 1.5}, "shap_newest": {"effect": -1.5},
                            "lime_newest": {"effect": 0.5, "rule": "aqi <= 40", "fit_r2": 0.4}}.items():
            pd.DataFrame([{"target": t, "model": "rf", "champion": "lstm", "city": "Miami", "forecast": 20.0,
                           "typical": 21.5, "origin_time": "2026-01-12T23:00:00+00:00", "input": "Rain", **extra}
                          for t in D.METRICS]).to_csv(tmp_path / f"{name}.csv", index=False)
        pd.DataFrame([{"hazard": h, "hits": 1, "misses": 0, "false_alarms": 2, "quiet_days": 5, "precision": 0.33, "recall": 1.0,
                       "first_day": "2026-11-15", "last_day": "2026-12-29"} for h in ("uv", "all")]).to_csv(tmp_path / "alert_quality.csv", index=False)
        monkeypatch.setattr(D, "REPORT_DIR", tmp_path)
        monkeypatch.setattr(D.alert_quality, "__defaults__", (tmp_path,))
        monkeypatch.setattr(D.explanations, "__defaults__", (tmp_path,))
        at.run()
        assert any("reliable" in h.value for h in at.subheader)
        assert not at.exception and any("The best model for this metric is LSTM" in m.value for m in at.markdown)
    text = " ".join(str(e.value) for e in [*at.info, *at.warning])
    assert ("No forecasts yet" in text) if empty else ("air quality" in text)
