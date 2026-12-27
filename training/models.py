"""Model families: Ridge, Random Forest (classical ML) and SARIMAX (statistical).

All models share one interface:
    fit(train_df)  ->  self
    predict(history_df, rows_df)  ->  DataFrame (index = rows_df.index, columns = TARGET_BASE)
`history_df` holds the recent past (needed by SARIMAX and the LSTM); `rows_df` are the forecast origins.
"""
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features.schema import TARGET_BASE, TARGET_COLS
from training.data import CityEncoder, feature_columns, model_inputs, to_datetime64

logger = logging.getLogger(__name__)

CLIP_RANGES = {
    "aqi": (0, 500), "temperature_c": (-30, 55), "precipitation_mm": (0, 300),
    "rain_probability": (0, 100), "humidity_pct": (0, 100), "uv_index": (0, 20),
    "wind_speed_kmh": (0, 300), "wind_dir_sin": (-1, 1), "wind_dir_cos": (-1, 1),
}
TRAIN_CLIP = {"precipitation_mm": 50.0}   # extreme hourly rain values would dominate squared error


def clip_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    out = preds.copy()
    for col, (lo, hi) in CLIP_RANGES.items():
        out[col] = out[col].clip(lo, hi)
    return out


def training_targets(train: pd.DataFrame) -> pd.DataFrame:
    y = train[TARGET_COLS].copy()
    y.columns = TARGET_BASE
    for col, hi in TRAIN_CLIP.items():
        y[col] = y[col].clip(upper=hi)
    return y


class BaseModel:
    name = "base"

    def fit(self, train: pd.DataFrame):
        raise NotImplementedError

    def predict(self, history: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "model.joblib")

    @classmethod
    def load(cls, directory: str | Path):
        return joblib.load(Path(directory) / "model.joblib")


class _PooledSklearn(BaseModel):
    """Shared code for pooled (all cities in one model) scikit-learn regressors."""

    def _make_estimator(self):
        raise NotImplementedError

    def fit(self, train: pd.DataFrame):
        self.features = feature_columns(train)
        self.encoder = CityEncoder(list(train["city"].unique()))
        X = model_inputs(train, self.features, self.encoder)
        Y = training_targets(train)
        self.y_mean, self.y_std = Y.mean(), Y.std().replace(0, 1.0)
        self.pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                      self._make_estimator())
        self.pipeline.fit(X, ((Y - self.y_mean) / self.y_std).to_numpy())
        return self

    def predict(self, history: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
        X = model_inputs(rows, self.features, self.encoder)
        raw = self.pipeline.predict(X) * self.y_std.to_numpy() + self.y_mean.to_numpy()
        return clip_predictions(pd.DataFrame(raw, columns=TARGET_BASE, index=rows.index))


class RidgeModel(_PooledSklearn):
    name = "ridge"

    def __init__(self, alpha: float = 30.0):
        self.alpha = alpha

    def _make_estimator(self):
        return Ridge(alpha=self.alpha)


class ForestModel(_PooledSklearn):
    name = "rf"

    def __init__(self, n_estimators: int = 150, max_depth: int = 14, min_samples_leaf: int = 8,
                 max_features: float = 0.5, seed: int = 42):
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth,
                           min_samples_leaf=min_samples_leaf, max_features=max_features,
                           n_jobs=-1, random_state=seed)

    def _make_estimator(self):
        return RandomForestRegressor(**self.params)

    def feature_importances(self) -> pd.Series:
        est = self.pipeline[-1]
        cols = self.features + self.encoder.columns()
        return pd.Series(est.feature_importances_, index=cols).sort_values(ascending=False)


class SarimaxModel(BaseModel):
    """One seasonal ARIMA per (city, metric), fitted on the most recent `fit_days` of training data.

    SARIMAX(1,0,1)x(1,0,0,24): short-term autoregression plus the daily cycle. Parameters are
    fitted once; at forecast time the Kalman filter is re-run on the last `window_hours` of history
    (no refitting) and the 24-step-ahead forecast is read off."""
    name = "sarimax"

    def __init__(self, order=(1, 0, 1), seasonal_order=(1, 0, 0, 24), fit_days: int = 45,
                 window_hours: int = 168, maxiter: int = 40):
        self.order, self.seasonal_order = order, seasonal_order
        self.fit_days, self.window_hours, self.maxiter = fit_days, window_hours, maxiter
        self.params: dict = {}

    def _spec(self, endog):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        # stationarity/invertibility enforced: a fitted model can never be explosive
        return SARIMAX(endog, order=self.order, seasonal_order=self.seasonal_order, trend="c",
                       enforce_stationarity=True, enforce_invertibility=True)

    def fit(self, train: pd.DataFrame):
        import warnings
        t0, failed = time.time(), 0
        for city, g in train.groupby("city"):
            g = g.sort_values("timestamp").tail(self.fit_days * 24)
            for target in TARGET_BASE:
                y = g[target].astype(float).to_numpy()
                try:
                    if np.nanstd(y) < 1e-9:
                        raise ValueError("constant series")
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        res = self._spec(y).fit(disp=False, maxiter=self.maxiter)
                    ok = np.all(np.isfinite(res.params))
                    self.params[(city, target)] = np.asarray(res.params) if ok else None
                    failed += 0 if ok else 1
                except Exception as exc:
                    logger.warning("SARIMAX fit failed for %s/%s: %s", city, target, exc)
                    self.params[(city, target)] = None
                    failed += 1
        logger.info("SARIMAX fitted %d series (%d fell back to naive) in %.0fs",
                    len(self.params), failed, time.time() - t0)
        return self

    def predict(self, history: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
        import warnings
        out = rows[TARGET_BASE].astype(float).copy()          # default = naive (current value)
        for city, rcity in rows.groupby("city"):
            h = history[history["city"] == city].sort_values("timestamp")
            ts = to_datetime64(h["timestamp"])
            pos = np.searchsorted(ts, to_datetime64(rcity["timestamp"]), side="right") - 1
            for target in TARGET_BASE:
                params = self.params.get((city, target))
                if params is None:
                    continue
                values = h[target].astype(float).to_numpy()
                preds = []
                for p, orig in zip(pos, rcity[target].to_numpy()):
                    window = values[max(0, p - self.window_hours + 1): p + 1]
                    if len(window) < 48 or np.isnan(window).any():
                        preds.append(orig)
                        continue
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            res = self._spec(window).filter(params)
                            f = float(res.forecast(24)[-1])
                        lo, hi = window.min(), window.max()
                        pad = 0.5 * (hi - lo)
                        # safety net: a forecast far outside anything seen in the last week is not trusted
                        preds.append(float(np.clip(f, lo - pad, hi + pad)) if hi > lo else orig)
                    except Exception:
                        preds.append(orig)
                out.loc[rcity.index, target] = preds
        return clip_predictions(out)
