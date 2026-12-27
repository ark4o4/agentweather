"""Loading, leakage-safe time splitting and shared helpers for model training."""
from pathlib import Path

import numpy as np
import pandas as pd

from features.engineer import feature_columns
from features.schema import TARGET_BASE, TARGET_COLS

VAL_DAYS = 45        # newest 45 days are held out for validation
GAP_HOURS = 24       # training targets must end before validation starts (no label leakage)
EVAL_STRIDE = 6      # all models are compared on the same origins: every 6th hour (00, 06, 12, 18 UTC)


def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values(["city", "timestamp"]).reset_index(drop=True)


def split_train_val(df: pd.DataFrame, val_days: int = VAL_DAYS, gap_hours: int = GAP_HOURS):
    """Chronological split. Returns (train, val), both with complete 24h targets.

    A training row at time t has its label at t+24h. Dropping a 24h gap guarantees no training
    label comes from the validation period."""
    labelled = df.dropna(subset=TARGET_COLS)
    val_start = labelled["timestamp"].max() - pd.Timedelta(days=val_days)
    train = labelled[labelled["timestamp"] < val_start - pd.Timedelta(hours=gap_hours)]
    val = labelled[labelled["timestamp"] >= val_start]
    return train.reset_index(drop=True), val.reset_index(drop=True)


def eval_subset(val: pd.DataFrame, stride: int = EVAL_STRIDE) -> pd.DataFrame:
    return val[val["timestamp"].dt.hour % stride == 0].reset_index(drop=True)


def to_datetime64(ts: pd.Series) -> np.ndarray:
    """tz-aware pandas timestamps -> plain numpy datetime64[ns] (UTC), safe for searchsorted/compare."""
    return pd.to_datetime(ts, utc=True).dt.tz_localize(None).to_numpy("datetime64[ns]")


def targets_of(df: pd.DataFrame) -> pd.DataFrame:
    """The 24h-ahead truth with the plain metric names (aqi, temperature_c, ...)."""
    return df[TARGET_COLS].rename(columns=dict(zip(TARGET_COLS, TARGET_BASE)))


class CityEncoder:
    """One-hot city columns so a single pooled model can serve every city."""

    def __init__(self, cities: list[str]):
        self.cities = sorted(cities)

    def columns(self) -> list[str]:
        return [f"city_{c}" for c in self.cities]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({f"city_{c}": (df["city"] == c).astype("float64") for c in self.cities},
                            index=df.index)


def model_inputs(df: pd.DataFrame, features: list[str], encoder: CityEncoder) -> pd.DataFrame:
    X = df.reindex(columns=features).astype("float64")
    return pd.concat([X, encoder.transform(df)], axis=1)


__all__ = ["load_csv", "split_train_val", "eval_subset", "targets_of", "CityEncoder",
           "model_inputs", "feature_columns", "to_datetime64"]
