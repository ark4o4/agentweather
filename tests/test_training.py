import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("statsmodels")
pytest.importorskip("torch")

from features.engineer import build_features  # noqa: E402
from features.impute import impute  # noqa: E402
from features.schema import TARGET_BASE, TARGET_COLS  # noqa: E402
from training.data import eval_subset, split_train_val, targets_of  # noqa: E402
from training.inference import ChampionForecaster  # noqa: E402
from training.lstm import LSTMModel, TorchLSTM  # noqa: E402
from training.metrics import baseline_predictions, evaluate, model_score, regression_metrics, summarize  # noqa: E402
from training.models import ForestModel, RidgeModel, SarimaxModel  # noqa: E402
from training.registry import HopsworksRegistry, LocalRegistry, model_name  # noqa: E402
from training.train import run_training  # noqa: E402


def make_features(days=60, cities=("Miami", "Tampa"), seed=0):
    """Hourly weather with a daily cycle and persistent (AR) noise, so models have something to learn."""
    rng = np.random.default_rng(seed)
    frames = []
    for k, city in enumerate(cities):
        ts = pd.date_range("2026-01-01", periods=days * 24, freq="h", tz="UTC")
        h = ts.hour.values
        ar = np.zeros(len(ts))
        for i in range(1, len(ts)):
            ar[i] = 0.95 * ar[i - 1] + rng.normal(0, 0.6)
        t = 23 + k + 5 * np.sin((h - 9) / 24 * 2 * np.pi) + ar
        rain = (rng.random(len(ts)) < 0.06) * rng.exponential(2.5, len(ts))
        frames.append(pd.DataFrame({
            "city": city, "timestamp": ts, "source": "open-meteo", "temperature_c": t,
            "humidity_pct": np.clip(75 - 2.2 * (t - 23) + rng.normal(0, 4, len(ts)), 20, 100),
            "precipitation_mm": rain, "rain_probability": np.clip(rain * 15 + rng.normal(8, 4, len(ts)), 0, 100),
            "wind_speed_kmh": np.abs(10 + 0.5 * ar + rng.normal(0, 2, len(ts))),
            "wind_direction_deg": (90 + 40 * ar + rng.normal(0, 20, len(ts))) % 360,
            "uv_index": np.clip(8 * np.sin((h - 6) / 12 * np.pi) * rng.uniform(0.7, 1.0, len(ts)), 0, None),
            "aqi": np.clip(45 + 3 * ar + rng.normal(0, 6, len(ts)), 5, 200), "pm2_5": rng.uniform(2, 20, len(ts)),
            "pm10": rng.uniform(5, 40, len(ts)), "ozone": rng.uniform(20, 90, len(ts)),
            "no2": rng.uniform(2, 20, len(ts)), "dust": rng.uniform(0, 15, len(ts)),
        }))
    return build_features(impute(pd.concat(frames, ignore_index=True)))


@pytest.fixture(scope="module")
def df():
    return make_features()


# ---------------------------------------------------------------- data + metrics
def test_split_has_no_label_leakage(df):
    train, val = split_train_val(df, val_days=10)
    assert train["timestamp"].max() + pd.Timedelta(hours=24) < val["timestamp"].min()
    assert train[TARGET_COLS].notna().all().all() and val[TARGET_COLS].notna().all().all()


def test_eval_subset_uses_every_sixth_hour(df):
    _, val = split_train_val(df, val_days=10)
    assert set(eval_subset(val)["timestamp"].dt.hour) == {0, 6, 12, 18}


def test_metrics_and_baseline_definition(df):
    m = regression_metrics([1, 2, 3, 4], [1, 2, 3, 6])
    assert m["rmse"] == pytest.approx(1.0) and m["mae"] == pytest.approx(0.5)
    _, val = split_train_val(df, val_days=10)
    rows = eval_subset(val)
    base = baseline_predictions(rows)
    assert (base["temperature_c"] == rows["temperature_c"]).all()      # forecast = current value
    ev = evaluate(rows, base, "baseline")
    assert {"ALL", "Miami", "Tampa"} == set(ev["city"])


# ---------------------------------------------------------------- the LSTM
def test_models_saved_before_the_move_to_pytorch_still_load_exactly():
    """Forward pass of the old NumPy LSTM, written out, against the same weights loaded into PyTorch."""
    rng = np.random.default_rng(1)
    F, H, O = 5, 7, 3
    w = {"W": rng.normal(size=(F + H, 4 * H)), "b": rng.normal(size=4 * H), "Wy": rng.normal(size=(H, O)), "by": rng.normal(size=O)}
    X = rng.normal(size=(6, 9, F)).astype(np.float32)
    h, c = np.zeros((6, H)), np.zeros((6, H))
    for t in range(9):
        z = np.concatenate([X[:, t], h], axis=1) @ w["W"] + w["b"]
        i, f, o = (1 / (1 + np.exp(-z[:, k * H:(k + 1) * H])) for k in (0, 1, 3))
        c = f * c + i * np.tanh(z[:, 2 * H:3 * H])
        h = o * np.tanh(c)
    net = TorchLSTM(F, H, O)
    net.load_numpy_weights(w)
    np.testing.assert_allclose(net.predict(X), h @ w["Wy"] + w["by"], atol=1e-5)


def test_lstm_learns_a_simple_sequence_task():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 8, 2)).astype(np.float32)
    Y = X[:, :, 0].sum(axis=1, keepdims=True).astype(np.float32) / 3      # needs memory across time steps
    net = TorchLSTM(2, 16, 1, seed=1)
    before = net.loss(X, Y)
    net.fit(X, Y, epochs=25, batch=32, lr=1e-2, patience=25)
    assert net.loss(X, Y) < 0.35 * before


# ---------------------------------------------------------------- model families
@pytest.mark.parametrize("make", [lambda: RidgeModel(), lambda: ForestModel(n_estimators=15, max_depth=8),
                                  lambda: LSTMModel(hidden=10, epochs=2),
                                  lambda: SarimaxModel(fit_days=10, window_hours=72, maxiter=10)])
def test_every_family_fits_predicts_saves_and_reloads(df, make, tmp_path):
    train, val = split_train_val(df, val_days=10)
    rows = eval_subset(val).head(24)
    model = make().fit(train)
    p1 = model.predict(df, rows)
    assert list(p1.columns) == TARGET_BASE and len(p1) == len(rows) and np.isfinite(p1.to_numpy()).all()
    assert (p1["humidity_pct"].between(0, 100)).all() and (p1["precipitation_mm"] >= 0).all()
    model.save(tmp_path / "m")
    (tmp_path / "m" / "meta.json").write_text(json.dumps({"kind": model.name}))
    from training.registry import load_model_dir
    p2 = load_model_dir(tmp_path / "m")[0].predict(df, rows)
    np.testing.assert_allclose(p1.to_numpy(), p2.to_numpy(), rtol=1e-4, atol=1e-4)


def test_ridge_and_forest_beat_the_naive_baseline_on_learnable_data(df):
    train, val = split_train_val(df, val_days=15)
    rows = eval_subset(val)
    parts = [evaluate(rows, baseline_predictions(rows), "baseline")]
    for model in (RidgeModel(), ForestModel(n_estimators=30, max_depth=10)):
        parts.append(evaluate(rows, model.fit(train).predict(df, rows), model.name))
    summ = summarize(pd.concat(parts))
    assert model_score(summ, "ridge") < 1.0 and model_score(summ, "rf") < 1.0


# ---------------------------------------------------------------- registry + training run
def test_local_registry_versions_and_loading(df, tmp_path):
    reg = LocalRegistry(tmp_path)
    train, _ = split_train_val(df, val_days=10)
    m = RidgeModel().fit(train)
    assert reg.load("agentweather_ridge") == (None, None)
    assert reg.register("agentweather_ridge", m, 0.9, {"aqi": 0.9}) == 1
    assert reg.register("agentweather_ridge", m, 0.8, {"aqi": 0.8}) == 2
    model, meta = reg.load("agentweather_ridge")
    assert reg.latest_version("agentweather_ridge") == 2 and meta["score"] == 0.8 and model.name == "ridge"


def test_training_registers_then_keeps_incumbent_unless_better(df, tmp_path):
    reg = LocalRegistry(tmp_path / "reg")
    out1 = run_training(df, ["ridge", "rf"], reg, quick=True, val_days=15, report_dir=tmp_path / "rep")
    assert all(d["decision"].startswith("promoted") for d in out1["decisions"])
    out2 = run_training(df, ["ridge", "rf"], reg, quick=True, val_days=15, report_dir=tmp_path / "rep")
    assert all(d["decision"].startswith("kept incumbent") for d in out2["decisions"])   # identical model: no promotion
    assert reg.latest_version("agentweather_ridge") == 1
    for f in ("model_comparison.md", "model_comparison.csv", "champions.json", "model_registry_log.csv"):
        assert (tmp_path / "rep" / f).exists()
    assert set(out2["champions"]["champions"]) == set(TARGET_BASE)


def test_a_worse_model_is_never_promoted(df, tmp_path):
    reg = LocalRegistry(tmp_path / "reg")
    run_training(df, ["rf"], reg, quick=True, val_days=15, report_dir=tmp_path / "rep")
    import training.train as tr
    original = tr.QUICK["rf"]
    tr.QUICK["rf"] = dict(n_estimators=2, max_depth=1)       # a deliberately bad forest
    try:
        out = run_training(df, ["rf"], reg, quick=True, val_days=15, report_dir=tmp_path / "rep")
    finally:
        tr.QUICK["rf"] = original
    assert out["decisions"][0]["decision"].startswith("kept incumbent")
    assert reg.latest_version("agentweather_rf") == 1


def test_champion_forecaster_uses_registered_models(df, tmp_path):
    reg = LocalRegistry(tmp_path / "reg")
    run_training(df, ["ridge", "rf"], reg, quick=True, val_days=15, report_dir=tmp_path / "rep")
    fc = ChampionForecaster.load(reg)
    _, val = split_train_val(df, val_days=15)
    rows = eval_subset(val).head(10)
    p = fc.predict(df, rows)
    assert list(p.columns) == TARGET_BASE and np.isfinite(p.to_numpy()).all()


def test_alert_quality_counts_hits_misses_and_false_alarms(df):
    from training.alert_quality import alert_quality
    ts = pd.date_range("2026-01-05 05:00", periods=72, freq="h", tz="UTC") - pd.Timedelta(hours=24)   # 3 Florida days
    calm = {"aqi": 40.0, "temperature_c": 20.0, "humidity_pct": 60.0, "uv_index": 2.0, "wind_speed_kmh": 10.0,
            "precipitation_mm": 0.0, "rain_probability": 5.0, "wind_dir_sin": 0.0, "wind_dir_cos": 1.0}
    preds = pd.DataFrame({t: calm[t] for t in TARGET_BASE}, index=range(72))
    truth = preds.copy()
    preds.loc[10, "aqi"], truth.loc[12, "aqi"] = 120.0, 130.0            # day 1: hit
    truth.loc[30, "wind_speed_kmh"] = 50.0                              # day 2: miss
    preds.loc[55, "uv_index"] = 9.0                                     # day 3: false alarm
    rows = truth.rename(columns=dict(zip(TARGET_BASE, TARGET_COLS))).assign(city="Miami", timestamp=ts)
    q = alert_quality(rows, preds).set_index("hazard")
    assert q.loc["air_quality", "hits"] == 1 and q.loc["wind", "misses"] == 1 and q.loc["uv", "false_alarms"] == 1
    assert q.loc["all", ["hits", "misses", "false_alarms", "quiet_days"]].tolist() == [1, 1, 1, 18]
    assert q.loc["all", "precision"] == 0.5 and pd.isna(q.loc["cold", "recall"])


def test_training_writes_alert_quality_with_every_family(df, tmp_path):
    run_training(df, ["ridge", "rf", "sarimax", "lstm"], LocalRegistry(tmp_path / "reg"), quick=True, val_days=8, report_dir=tmp_path)
    q = pd.read_csv(tmp_path / "alert_quality.csv")
    assert q["hazard"].iloc[-1] == "all" and q[["hits", "misses", "false_alarms", "quiet_days"]].iloc[0].sum() >= 14


# ---------------------------------------------------------------- Hopsworks wrapper (fake client)
class _FakeModel:
    def __init__(self, store, name, version, metrics):
        self.store, self.name, self.version, self.metrics = store, name, version, metrics

    def save(self, path):
        import shutil
        shutil.copytree(path, self.store["dirs"].setdefault((self.name, self.version), path + "_stored"),
                        dirs_exist_ok=True)

    def download(self):
        return self.store["dirs"][(self.name, self.version)]


class _FakeMR:
    def __init__(self):
        self.store = {"dirs": {}, "models": {}}
        mr = self

        class _Py:
            @staticmethod
            def create_model(name, metrics=None, description=None):
                v = len(mr.store["models"].setdefault(name, [])) + 1
                m = _FakeModel(mr.store, name, v, metrics)
                mr.store["models"][name].append(m)
                return m
        self.python = _Py()

    def get_models(self, name):
        if name not in self.store["models"]:
            raise RuntimeError("404")
        return self.store["models"][name]


def test_hopsworks_registry_round_trip_with_fake_client(df, tmp_path):
    class _Project:
        def __init__(self):
            self.mr = _FakeMR()

        def get_model_registry(self):
            return self.mr

    reg = HopsworksRegistry(project=_Project())
    train, _ = split_train_val(df, val_days=10)
    assert reg.load("agentweather_ridge") == (None, None)
    v = reg.register("agentweather_ridge", RidgeModel().fit(train), 0.7, {"aqi": 0.7})
    assert v == 1 and reg.latest_version("agentweather_ridge") == 1
    model, meta = reg.load("agentweather_ridge")
    assert model.name == "ridge" and meta["score"] == 0.7
    reg.save_champions({"champions": {"aqi": "ridge"}})
    assert reg.load_champions()["champions"]["aqi"] == "ridge"


# ---------------------------------------------------------------- data-source selection
def test_store_failure_falls_back_to_rebuilding_from_sources(monkeypatch, df):
    import training.train as tr

    def boom():
        raise RuntimeError("feature store unreachable")

    monkeypatch.setattr("features.store.connect", boom)
    monkeypatch.setattr(tr, "run_backfill", lambda days: (df, None, None))
    out = tr.load_training_frame("store")
    assert len(out) == len(df)


def test_csv_source_reads_the_backfill_file(df, tmp_path):
    import training.train as tr
    path = tmp_path / "b.csv"
    df.to_csv(path, index=False)
    assert len(tr.load_training_frame("csv", str(path))) == len(df)


def test_store_only_columns_are_never_used_as_model_inputs(df):
    from features.engineer import feature_columns
    extra = df.assign(ts_epoch=1, logged_epoch=2)
    assert "ts_epoch" not in feature_columns(extra) and "logged_epoch" not in feature_columns(extra)


def test_sarimax_forecasts_stay_within_a_sane_range_of_recent_data():
    """Regression: an unconstrained SARIMAX on zero-inflated rain produced forecasts of ~40 mm."""
    df = make_features(days=40, cities=("Miami",), seed=3)
    train, val = split_train_val(df, val_days=10)
    rows = eval_subset(val)
    model = SarimaxModel(fit_days=20, window_hours=96, maxiter=15).fit(train)
    p = model.predict(df, rows)
    recent_max = df["precipitation_mm"].max()
    assert p["precipitation_mm"].max() <= 1.5 * recent_max + 1e-9
    assert p["temperature_c"].between(df["temperature_c"].min() - 10, df["temperature_c"].max() + 10).all()
