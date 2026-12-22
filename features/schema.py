"""Shared column names and helpers for the feature pipeline."""
import pandas as pd

KEY = ["city", "timestamp"]

WEATHER_COLS = [
    "temperature_c", "humidity_pct", "precipitation_mm", "rain_probability",
    "wind_speed_kmh", "wind_direction_deg", "uv_index",
]
AQ_COLS = ["aqi", "pm2_5", "pm10", "ozone", "no2", "dust"]
RAW_COLS = WEATHER_COLS + AQ_COLS
CROSSCHECK_COLS = ["aqicn_aqi", "aqicn_station", "aqi_diff"]

# Quantities the models predict 24h ahead (wind direction is predicted as sin/cos).
TARGET_BASE = [
    "aqi", "temperature_c", "precipitation_mm", "rain_probability",
    "humidity_pct", "uv_index", "wind_speed_kmh", "wind_dir_sin", "wind_dir_cos",
]
TARGET_COLS = [f"target_{c}" for c in TARGET_BASE]


def to_utc_ns(ts) -> pd.Series:
    """Normalise any timestamp column to tz-aware UTC with ns resolution."""
    return pd.to_datetime(ts, utc=True).astype("datetime64[ns, UTC]")
