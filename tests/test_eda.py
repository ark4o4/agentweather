import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from analysis import eda  # noqa: E402
from features.engineer import build_features  # noqa: E402
from features.impute import impute  # noqa: E402


def synthetic(days=60, cities=("Miami", "Tampa")):
    rng = np.random.default_rng(0)
    frames = []
    for k, city in enumerate(cities):
        ts = pd.date_range("2026-01-01", periods=days * 24, freq="h", tz="UTC")
        h = ts.hour.values
        t = 22 + k + 5 * np.sin((h - 9) / 24 * 2 * np.pi) + rng.normal(0, 1, len(ts))
        rain = (rng.random(len(ts)) < 0.08) * rng.exponential(2, len(ts))
        frames.append(pd.DataFrame({
            "city": city, "timestamp": ts, "source": "open-meteo",
            "temperature_c": t, "humidity_pct": np.clip(75 - 2 * (t - 22) + rng.normal(0, 5, len(ts)), 20, 100),
            "precipitation_mm": rain, "rain_probability": np.clip(rain * 20 + rng.normal(10, 5, len(ts)), 0, 100),
            "wind_speed_kmh": np.abs(rng.normal(12, 4, len(ts))), "wind_direction_deg": rng.uniform(0, 360, len(ts)),
            "uv_index": np.clip(8 * np.sin((h - 6) / 12 * np.pi) * rng.uniform(0.5, 1.0, len(ts)), 0, None),
            "aqi": np.clip(rng.normal(45, 15, len(ts)), 5, 200), "pm2_5": rng.uniform(2, 20, len(ts)),
            "pm10": rng.uniform(5, 40, len(ts)), "ozone": rng.uniform(20, 90, len(ts)),
            "no2": rng.uniform(2, 20, len(ts)), "dust": rng.uniform(0, 15, len(ts)),
        }))
    return build_features(impute(pd.concat(frames, ignore_index=True)))


def test_tables_have_expected_shape_and_values():
    df = synthetic()
    s = eda.summary_table(df)
    assert set(s["city"]) == {"Miami", "Tampa"} and set(s["metric"]) == set(eda.METRICS)
    assert (s[s.metric == "precipitation_mm"].pct_zero > 50).all()
    b = eda.baseline_table(df)
    assert {"naive_rmse", "naive_mae", "naive_r2"} <= set(b.columns)
    assert (b.naive_rmse > 0).all()
    assert np.allclose(eda.aqi_category_table(df).sum(axis=1), 100, atol=0.2)


def test_run_all_writes_figures_tables_and_findings(tmp_path):
    out = eda.run_all(synthetic(), tmp_path / "figs", tmp_path / "tables")
    assert len(out["figures"]) == 7 and all((tmp_path / "figs").glob("*.png"))
    assert (tmp_path / "tables" / "eda_findings.md").exists()
    assert "naive baseline" in out["findings"] and "Miami" in out["findings"]
