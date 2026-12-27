"""LSTM forecaster implemented in NumPy (no deep-learning framework needed).

NumpyLSTM  : one LSTM layer + linear read-out, trained with backpropagation through time and Adam.
             Its gradients are verified against finite differences in tests/test_training.py.
LSTMModel  : turns the last `lookback` hours of every city into a sequence and predicts all nine
             24h-ahead targets at once (one pooled model, city one-hot appended to each time step).
"""
import copy
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features.schema import TARGET_BASE
from training.data import CityEncoder, to_datetime64
from training.models import BaseModel, clip_predictions, training_targets

logger = logging.getLogger(__name__)

SEQ_FEATURES = ["temperature_c", "humidity_pct", "precipitation_mm", "rain_probability",
                "wind_speed_kmh", "wind_dir_sin", "wind_dir_cos", "uv_index", "aqi", "pm2_5",
                "ozone", "heat_index_c", "hour_sin", "hour_cos"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class NumpyLSTM:
    """Gate order in the weight matrix: input, forget, candidate, output."""

    def __init__(self, n_in: int, hidden: int, n_out: int, seed: int = 0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        k = 1.0 / np.sqrt(hidden)
        self.n_in, self.hidden, self.n_out, self.dtype = n_in, hidden, n_out, dtype
        b = np.zeros(4 * hidden)
        b[hidden:2 * hidden] = 1.0                       # forget-gate bias: remember by default
        self.p = {"W": rng.uniform(-k, k, (n_in + hidden, 4 * hidden)), "b": b,
                  "Wy": rng.uniform(-k, k, (hidden, n_out)), "by": np.zeros(n_out)}
        self.p = {k_: v.astype(dtype) for k_, v in self.p.items()}

    # ------------------------------------------------------------------ forward / backward
    def forward(self, X, keep: bool = False):
        N, T, F = X.shape
        H, W, b = self.hidden, self.p["W"], self.p["b"]
        h = np.zeros((N, H), self.dtype)
        c = np.zeros((N, H), self.dtype)
        cache = []
        for t in range(T):
            z_in = np.concatenate([X[:, t, :], h], axis=1)
            z = z_in @ W + b
            i, f = _sigmoid(z[:, :H]), _sigmoid(z[:, H:2 * H])
            g, o = np.tanh(z[:, 2 * H:3 * H]), _sigmoid(z[:, 3 * H:])
            c_new = f * c + i * g
            tc = np.tanh(c_new)
            if keep:
                cache.append((z_in, i, f, g, o, c, tc))
            h, c = o * tc, c_new
        y = h @ self.p["Wy"] + self.p["by"]
        return y, (cache, h)

    def loss_and_grads(self, X, Y):
        N, T, F = X.shape
        H, W = self.hidden, self.p["W"]
        y, (cache, hT) = self.forward(X, keep=True)
        diff = y - Y
        loss = float((diff ** 2).sum() / diff.size)
        dy = (2.0 / diff.size) * diff
        grads = {"Wy": hT.T @ dy, "by": dy.sum(0), "W": np.zeros_like(W), "b": np.zeros(4 * H, self.dtype)}
        dh, dc = dy @ self.p["Wy"].T, np.zeros((N, H), self.dtype)
        for t in range(T - 1, -1, -1):
            z_in, i, f, g, o, c_prev, tc = cache[t]
            do = dh * tc
            dc = dc + dh * o * (1.0 - tc ** 2)
            di, df, dg = dc * g, dc * c_prev, dc * i
            dc = dc * f                                   # flows to the previous time step
            dz = np.concatenate([di * i * (1 - i), df * f * (1 - f), dg * (1 - g ** 2), do * o * (1 - o)], axis=1)
            grads["W"] += z_in.T @ dz
            grads["b"] += dz.sum(0)
            dh = (dz @ W.T)[:, F:]
        return loss, grads

    def predict(self, X, batch: int = 4096):
        return np.vstack([self.forward(X[i:i + batch])[0] for i in range(0, len(X), batch)])

    def loss(self, X, Y):
        P = self.predict(X)
        return float(((P - Y) ** 2).mean())

    # ------------------------------------------------------------------ training
    def fit(self, X, Y, X_val=None, Y_val=None, epochs=25, batch=128, lr=4e-3, patience=4,
            clip=5.0, weight_decay=1e-5, seed=0, verbose=False):
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(x) for k, x in self.p.items()}
        step, best, best_p, bad = 0, np.inf, None, 0
        history = []
        for epoch in range(epochs):
            order = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                idx = order[s:s + batch]
                loss, grads = self.loss_and_grads(X[idx], Y[idx])
                for k in ("W", "Wy"):
                    grads[k] = grads[k] + weight_decay * self.p[k]
                norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
                scale = min(1.0, clip / (norm + 1e-12))
                step += 1
                for k in self.p:
                    g = grads[k] * scale
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g * g
                    mh, vh = m[k] / (1 - 0.9 ** step), v[k] / (1 - 0.999 ** step)
                    self.p[k] = (self.p[k] - lr * mh / (np.sqrt(vh) + 1e-8)).astype(self.dtype)
            val = self.loss(X_val, Y_val) if X_val is not None else self.loss(X[:2000], Y[:2000])
            history.append(val)
            if verbose:
                logger.info("epoch %d  val loss %.4f", epoch + 1, val)
            if val < best - 1e-5:
                best, best_p, bad = val, copy.deepcopy(self.p), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_p is not None:
            self.p = best_p
        return history


class LSTMModel(BaseModel):
    name = "lstm"

    def __init__(self, lookback: int = 24, hidden: int = 64, epochs: int = 40, batch: int = 128,
                 lr: float = 2e-3, patience: int = 8, seed: int = 7):
        self.cfg = dict(lookback=lookback, hidden=hidden, epochs=epochs, batch=batch, lr=lr,
                        patience=patience, seed=seed)

    # ---------------------------------------------------------------- feature plumbing
    def _signals(self, df: pd.DataFrame) -> np.ndarray:
        S = df.reindex(columns=SEQ_FEATURES).astype("float64").copy()
        S["precipitation_mm"] = np.log1p(S["precipitation_mm"].clip(lower=0))
        return S.to_numpy()

    def _windows(self, history: pd.DataFrame, rows: pd.DataFrame):
        """Returns X (n, lookback, F) and a boolean mask of rows that have a complete window."""
        L = self.cfg["lookback"]
        n_feat = len(SEQ_FEATURES) + len(self.encoder.cities)
        X = np.zeros((len(rows), L, n_feat), np.float32)
        valid = np.zeros(len(rows), bool)
        for city, rcity in rows.groupby("city"):
            h = history[history["city"] == city].sort_values("timestamp")
            sig = (np.nan_to_num((self._signals(h) - self.mu) / self.sd)).astype(np.float32)
            onehot = np.tile((np.array(self.encoder.cities) == city).astype(np.float32), (len(h), 1))
            seq = np.concatenate([sig, onehot], axis=1)
            ts = to_datetime64(h["timestamp"])
            r_ts = to_datetime64(rcity["timestamp"])
            pos = np.searchsorted(ts, r_ts, side="right") - 1
            good = (pos >= L - 1) & (ts[np.clip(pos, 0, len(ts) - 1)] == r_ts)
            idx = np.clip(pos, L - 1, None)[:, None] + np.arange(-L + 1, 1)[None, :]
            span = ts[np.clip(idx[:, -1], 0, len(ts) - 1)] - ts[np.clip(idx[:, 0], 0, len(ts) - 1)]
            good &= span == np.timedelta64(L - 1, "h")
            where = rows.index.get_indexer(rcity.index)
            X[where[good]] = seq[np.clip(idx[good], 0, len(ts) - 1)]
            valid[where[good]] = True
        return X, valid

    # ---------------------------------------------------------------- fit / predict
    def fit(self, train: pd.DataFrame):
        t0 = time.time()
        self.encoder = CityEncoder(list(train["city"].unique()))
        S = self._signals(train)
        self.mu, self.sd = np.nanmean(S, axis=0), np.nanstd(S, axis=0)
        self.sd[self.sd == 0] = 1.0
        X, valid = self._windows(train, train)
        Y = training_targets(train)
        self.y_mean, self.y_std = Y.mean().to_numpy(), Y.std().replace(0, 1.0).to_numpy()
        Ys = ((Y.to_numpy() - self.y_mean) / self.y_std).astype(np.float32)
        ts = to_datetime64(train["timestamp"])
        keep = valid & ~np.isnan(Ys).any(axis=1)
        cut = np.quantile(ts[keep].astype("int64"), 0.9)
        is_hold = keep & (ts.astype("int64") >= cut)
        is_fit = keep & ~is_hold
        self.net = NumpyLSTM(X.shape[2], self.cfg["hidden"], len(TARGET_BASE), seed=self.cfg["seed"])
        hist = self.net.fit(X[is_fit], Ys[is_fit], X[is_hold], Ys[is_hold], epochs=self.cfg["epochs"],
                            batch=self.cfg["batch"], lr=self.cfg["lr"], patience=self.cfg["patience"],
                            seed=self.cfg["seed"])
        self.train_history = hist
        logger.info("LSTM trained on %d windows, %d epochs, best hold-out loss %.3f, %.0fs",
                    is_fit.sum(), len(hist), min(hist), time.time() - t0)
        return self

    def predict(self, history: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
        out = rows[TARGET_BASE].astype(float).copy()       # rows without a full window stay naive
        X, valid = self._windows(history, rows)
        if valid.any():
            P = self.net.predict(X[valid]) * self.y_std + self.y_mean
            out.iloc[np.flatnonzero(valid)] = P
        return clip_predictions(out)

    # ---------------------------------------------------------------- persistence
    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "weights.npz", **self.net.p)
        meta = {"cfg": self.cfg, "cities": self.encoder.cities, "mu": self.mu.tolist(),
                "sd": self.sd.tolist(), "y_mean": self.y_mean.tolist(), "y_std": self.y_std.tolist(),
                "n_in": self.net.n_in}
        (directory / "lstm.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        meta = json.loads((directory / "lstm.json").read_text())
        model = cls(**meta["cfg"])
        model.encoder = CityEncoder(meta["cities"])
        model.mu, model.sd = np.array(meta["mu"]), np.array(meta["sd"])
        model.y_mean, model.y_std = np.array(meta["y_mean"]), np.array(meta["y_std"])
        model.net = NumpyLSTM(meta["n_in"], meta["cfg"]["hidden"], len(TARGET_BASE))
        with np.load(directory / "weights.npz") as w:
            model.net.p = {k: w[k] for k in w.files}
        return model
