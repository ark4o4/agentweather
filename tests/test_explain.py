import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap")
pytest.importorskip("lime")

from features.schema import TARGET_BASE  # noqa: E402
from tests.test_training import make_features  # noqa: E402
from training.data import split_train_val  # noqa: E402
from training.explain import explain, group_of, newest_rows, pick_models, shap_values  # noqa: E402
from training.models import ForestModel, RidgeModel  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    df = make_features(days=40)
    train, val = split_train_val(df, val_days=8)
    return df, train, val, {"ridge": RidgeModel().fit(train), "rf": ForestModel(n_estimators=10, max_depth=6).fit(train)}


@pytest.mark.parametrize("family", ["ridge", "rf"])
def test_shap_effects_add_up_to_the_forecast(setup, family):
    """The defining property of SHAP: typical value + all effects = the model's own output."""
    _, train, val, models = setup
    rows, model = val.head(20), models[family]
    sv, base = shap_values(model, train.head(300), rows)
    pred = model.predict(None, rows).to_numpy()
    t = [TARGET_BASE.index(c) for c in ("temperature_c", "aqi", "humidity_pct")]      # never clipped in this data
    np.testing.assert_allclose((base + sv.sum(axis=1))[:, t], pred[:, t], atol=1e-3)


def test_explain_covers_every_metric_and_city(setup, tmp_path):
    df, train, val, models = setup
    champs = {t: "ridge" for t in TARGET_BASE} | {"humidity_pct": "sarimax", "uv_index": "rf"}
    rmse = {("ridge", "humidity_pct"): 2.0, ("rf", "humidity_pct"): 1.0}
    out = explain(models, champs, rmse, train, val, newest_rows(df), tmp_path)
    imp = out["shap_importance"]
    assert set(imp["target"]) == set(TARGET_BASE)
    hum = imp[imp["target"] == "humidity_pct"].iloc[0]
    assert hum["model"] == "rf" and hum["champion"] == "sarimax"             # says that it is a stand-in
    assert len(out["lime_newest"].groupby(["target", "city"])) == len(TARGET_BASE) * 2
    one = out["shap_newest"].query("target == 'temperature_c' and city == 'Miami'")
    assert one["typical"].iloc[0] + one["effect"].sum() == pytest.approx(one["forecast"].iloc[0], abs=1e-3)
    for f in ("shap_importance.csv", "shap_newest.csv", "lime_newest.csv", "figures/shap_importance.png"):
        assert (tmp_path / f).exists()


def test_the_command_reads_the_env_file():
    import subprocess
    import sys
    code = "import sys, training.explain; sys.exit('features.config' not in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_grouping_and_model_choice():
    assert group_of("temperature_c_mean_24h") == group_of("temperature_c_diff_3h") == group_of("temperature_c") == "Temperature"
    assert group_of("precip_sum_24h") == "Rain" and group_of("city_Miami") == "City"
    assert group_of("pm2_5") == "PM2.5"
    assert set(pick_models({}, {}, {"ridge": object()}).values()) == {"ridge"}


def test_a_failing_explanation_never_breaks_training(tmp_path, monkeypatch):
    import training.explain as ex
    from training.registry import LocalRegistry
    from training.train import run_training

    def boom(*a, **k):
        raise RuntimeError("shap broke")
    monkeypatch.setattr(ex, "explain", boom)
    out = run_training(make_features(days=40), ["ridge"], LocalRegistry(tmp_path / "m"), quick=True, val_days=8,
                       report_dir=tmp_path / "r")
    assert out["champions"]["champions"] and isinstance(out["summary"], pd.DataFrame)
