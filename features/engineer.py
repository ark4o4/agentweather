"""Feature engineering and 24h-ahead targets."""
import numpy as np
import pandas as pd

from features.schema import KEY, TARGET_BASE, TARGET_COLS

ROLL_COLS = ["temperature_c", "humidity_pct", "aqi", "wind_speed_kmh", "uv_index"]
ROLL_WINDOWS = [3, 6, 24]
DIFF_COLS = ["temperature_c", "humidity_pct", "aqi", "wind_speed_kmh"]
DIFF_LAGS = [1, 3]

NON_FEATURE = set(KEY) | set(TARGET_COLS) | {
    "source", "n_imputed", "is_imputed", "aqicn_aqi", "aqicn_station", "aqi_diff",
    "wind_direction_deg",  # circular -> modelled through wind_dir_sin/cos
    "ts_epoch", "logged_epoch",  # integer event-time keys added by the feature store writer
}


def heat_index_c(temp_c: pd.Series, rh: pd.Series) -> pd.Series:
    """NWS Rothfusz regression ('feels like'). Below 80F / 40% RH it equals the air temp."""
    t = temp_c * 9 / 5 + 32
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh
          - 6.83783e-3 * t**2 - 5.481717e-2 * rh**2 + 1.22874e-3 * t**2 * rh
          + 8.5282e-4 * t * rh**2 - 1.99e-6 * t**2 * rh**2)
    hi = np.where((t >= 80) & (rh >= 40), hi, t)
    return pd.Series((hi - 32) * 5 / 9, index=temp_c.index)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["month"] = ts.dt.month
    df["day_of_year"] = ts.dt.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)
    return df


def add_wind_and_derived(df: pd.DataFrame) -> pd.DataFrame:
    rad = np.deg2rad(df["wind_direction_deg"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)
    df["heat_index_c"] = heat_index_c(df["temperature_c"], df["humidity_pct"])
    return df


def add_rolling_and_change(df: pd.DataFrame) -> pd.DataFrame:
    by_city = df.groupby("city", sort=False)
    for col in ROLL_COLS:
        for w in ROLL_WINDOWS:
            df[f"{col}_mean_{w}h"] = by_city[col].transform(
                lambda s, w=w: s.rolling(w, min_periods=1).mean())
    for w in (3, 24):
        df[f"precip_sum_{w}h"] = by_city["precipitation_mm"].transform(
            lambda s, w=w: s.rolling(w, min_periods=1).sum())
    for col in DIFF_COLS:
        for lag in DIFF_LAGS:
            df[f"{col}_diff_{lag}h"] = by_city[col].diff(lag)
    return df


def add_targets(df: pd.DataFrame, horizon: int = 24) -> pd.DataFrame:
    """target_X at time t = X at time t+horizon. Matching is by timestamp, not row
    position, so gaps cannot silently misalign. The newest `horizon` hours get NaN
    targets: those rows are used only for forecasting."""
    future = df[KEY + TARGET_BASE].copy()
    future["timestamp"] = future["timestamp"] - pd.Timedelta(hours=horizon)
    future = future.rename(columns={c: f"target_{c}" for c in TARGET_BASE})
    return df.merge(future, on=KEY, how="left")


def build_features(df: pd.DataFrame, horizon: int = 24) -> pd.DataFrame:
    df = df.sort_values(KEY).reset_index(drop=True).copy()
    df = add_time_features(df)
    df = add_wind_and_derived(df)
    df = add_rolling_and_change(df)
    df = add_targets(df, horizon)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Numeric model inputs (everything except keys, targets, flags and cross-checks)."""
    return [c for c in df.columns
            if c not in NON_FEATURE and pd.api.types.is_numeric_dtype(df[c])]
