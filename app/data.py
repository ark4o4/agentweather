"""Everything the dashboard shows, computed from state/ and report/. No Streamlit in here, so it is easy to test."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from agents.curve import latest_curve
from agents.state_store import StateStore
from features.schema import TARGET_BASE

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = Path(os.getenv("AGENTWEATHER_STATE", ROOT / "state"))
REPORT_DIR = Path(os.getenv("AGENTWEATHER_REPORT", ROOT / "report"))
LOCAL_TZ = "America/New_York"

# column -> (title, unit)
METRICS = {
    "temperature_c": ("Temperature", "°C"), "aqi": ("Air quality index", "AQI"),
    "rain_probability": ("Chance of rain", "%"), "precipitation_mm": ("Rain", "mm/h"),
    "humidity_pct": ("Humidity", "%"), "uv_index": ("UV index", "UV"),
    "wind_speed_kmh": ("Wind speed", "km/h"),
}
MODEL_NAMES = {"ridge": "Ridge", "rf": "Random Forest", "sarimax": "SARIMAX", "lstm": "LSTM",
               "baseline": "Naive baseline", "naive-fallback": "Naive fallback"}


def nice(name: str) -> str:
    if name in METRICS:
        return METRICS[name][0]
    return {"wind_dir_sin": "Wind direction (sin)", "wind_dir_cos": "Wind direction (cos)", "pm2_5": "PM2.5",
            "ozone": "Ozone", "heat_index_c": "Feels-like temperature"}.get(name, name.replace("_", " ").capitalize())


def is_true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower() == "true"


def load_state(state_dir: Path = STATE_DIR) -> dict[str, pd.DataFrame]:
    from agents.state_store import TABLES
    store = StateStore(state_dir)
    return {t: store.read(t) for t in TABLES}


def as_of(state: dict) -> pd.Timestamp | None:
    """The newest hour of real weather the agents have seen."""
    led = state["forecast_ledger"]
    return None if led.empty else led["origin_time"].max()


def next_24h(state: dict, city: str) -> pd.DataFrame:
    now = as_of(state)
    return pd.DataFrame() if now is None else latest_curve(state["forecast_ledger"], city, now)


def recent_observations(state: dict, city: str, hours: int = 48) -> pd.DataFrame:
    obs = state["observations"]
    obs = obs[obs["city"] == city].sort_values("timestamp")
    return obs if obs.empty else obs[obs["timestamp"] > obs["timestamp"].max() - pd.Timedelta(hours=hours)]


def scored_forecasts(state: dict) -> pd.DataFrame:
    """Every forecast whose hour has passed, next to what happened and to the naive forecast."""
    led, obs = state["forecast_ledger"], state["observations"]
    cols = ["forecast_for", "city", "target", "value", "model_family", "actual", "naive"]
    if led.empty or obs.empty:
        return pd.DataFrame(columns=cols)
    long = obs.melt(["timestamp", "city"], TARGET_BASE, "target", "actual")
    out = led.merge(long, left_on=["forecast_for", "city", "target"], right_on=["timestamp", "city", "target"])
    base = long.rename(columns={"actual": "naive", "timestamp": "origin_time"})
    out = out.drop(columns="timestamp").merge(base, on=["origin_time", "city", "target"], how="left")
    return out[cols].dropna(subset=["value", "actual"]).sort_values("forecast_for").reset_index(drop=True)


def accuracy_table(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in TARGET_BASE:
        d = scored[scored["target"] == t].dropna(subset=["naive"])
        if d.empty:
            continue
        rmse = float(np.sqrt(((d["value"] - d["actual"]) ** 2).mean()))
        base = float(np.sqrt(((d["naive"] - d["actual"]) ** 2).mean()))
        rows.append({"Metric": nice(t), "Forecasts checked": len(d), "Our error (RMSE)": rmse,
                     "Naive error (RMSE)": base,
                     "Better than naive?": "Yes" if rmse < base else ("Same" if rmse == base else "No")})
    return pd.DataFrame(rows)


def latest_drift(state: dict) -> pd.DataFrame:
    """The newest real (not simulated) scores, separately for data drift and model drift."""
    log = state["drift_log"]
    log = log[log["kind"].isin(["data", "model"]) & ~is_true(log["simulated"])] if len(log) else log
    log = log.sort_values("ts", kind="stable")
    return log if log.empty else log[log["run_id"] == log.groupby("kind")["run_id"].transform("last")]


def alert_quality(report_dir: Path = REPORT_DIR) -> pd.DataFrame | None:
    """How the alert rules did on the validation period (training/alert_quality.py), or None before the first run."""
    path = report_dir / "alert_quality.csv"
    return pd.read_csv(path) if path.exists() else None


def explanations(report_dir: Path = REPORT_DIR) -> dict[str, pd.DataFrame] | None:
    """SHAP and LIME results written by training/explain.py, or None before the first run."""
    names = ("shap_importance", "shap_newest", "lime_newest")
    if not all((report_dir / f"{n}.csv").exists() for n in names):
        return None
    return {n: pd.read_csv(report_dir / f"{n}.csv") for n in names}


def retraining_events(state: dict) -> pd.DataFrame:
    log = state["drift_log"]
    if log.empty:
        return log
    told = log[log["kind"] == "team_alert"].drop_duplicates("run_id", keep="last").set_index("run_id")["action"]
    out = log[log["kind"] == "action"].sort_values("ts", ascending=False)
    return out.assign(team_alert=out["run_id"].map(told))
