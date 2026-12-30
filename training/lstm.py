"""LSTM forecaster (PyTorch).

TorchLSTM  : one LSTM layer and a linear read-out, trained with Adam and early stopping.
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
import torch
from torch import nn

from features.schema import TARGET_BASE
from training.data import CityEncoder, to_datetime64
from training.models import BaseModel, clip_predictions, training_targets

logger = logging.getLogger(__name__)

SEQ_FEATURES = ["temperature_c", "humidity_pct", "precipitation_mm", "rain_probability",
                "wind_speed_kmh", "wind_dir_sin", "wind_dir_cos", "uv_index", "aqi", "pm2_5",
                "ozone", "heat_index_c", "hour_sin", "hour_cos"]


class TorchLSTM(nn.Module):
    """nn.LSTM over the input window, then a linear layer on the last hidden state."""

    def __init__(self, n_in: int, hidden: int, n_out: int, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_out)
        with torch.no_grad():                            # forget-gate bias 1: remember by default
            for name, bias in (("bias_ih_l0", 1.0), ("bias_hh_l0", 0.0)):
                b = getattr(self.lstm, name)
                b.zero_()
                b[hidden:2 * hidden] = bias

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])

    def predict(self, X, batch: int = 4096) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            return np.vstack([self(torch.as_tensor(X[i:i + batch], dtype=torch.float32)).numpy()
                              for i in range(0, len(X), batch)])

    def loss(self, X, Y) -> float:
        return float(((self.predict(X) - Y) ** 2).mean())

    def fit(self, X, Y, X_val=None, Y_val=None, epochs=25, batch=128, lr=4e-3, patience=4,
            clip=5.0, weight_decay=1e-5, seed=0) -> list[float]:
        """Adam on the mean squared error, gradient clipping, and early stopping on the hold-out loss."""
        order = torch.Generator().manual_seed(seed)
        optimiser = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        mse = nn.MSELoss()
        X_t, Y_t = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(Y, dtype=torch.float32)
        best, best_state, bad, history = np.inf, None, 0, []
        for epoch in range(epochs):
            self.train()
            for idx in torch.randperm(len(X_t), generator=order).split(batch):
                optimiser.zero_grad()
                mse(self(X_t[idx]), Y_t[idx]).backward()
                nn.utils.clip_grad_norm_(self.parameters(), clip)
                optimiser.step()
            val = self.loss(X_val, Y_val) if X_val is not None else self.loss(X[:2000], Y[:2000])
            history.append(val)
            if val < best - 1e-5:
                best, best_state, bad = val, copy.deepcopy(self.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            self.load_state_dict(best_state)
        return history

    def load_numpy_weights(self, w) -> None:
        """Models registered before the move to PyTorch came from a hand-written NumPy LSTM. It used the same
        equations and gate order, so its weights fit here exactly and those versions still load."""
        n_in = self.lstm.input_size
        with torch.no_grad():
            self.lstm.weight_ih_l0.copy_(torch.as_tensor(w["W"][:n_in].T))
            self.lstm.weight_hh_l0.copy_(torch.as_tensor(w["W"][n_in:].T))
            self.lstm.bias_ih_l0.copy_(torch.as_tensor(w["b"]))
            self.lstm.bias_hh_l0.zero_()
            self.head.weight.copy_(torch.as_tensor(w["Wy"].T))
            self.head.bias.copy_(torch.as_tensor(w["by"]))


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
        self.net = TorchLSTM(X.shape[2], self.cfg["hidden"], len(TARGET_BASE), seed=self.cfg["seed"])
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
        torch.save(self.net.state_dict(), directory / "weights.pt")
        meta = {"cfg": self.cfg, "cities": self.encoder.cities, "mu": self.mu.tolist(),
                "sd": self.sd.tolist(), "y_mean": self.y_mean.tolist(), "y_std": self.y_std.tolist(),
                "n_in": self.net.lstm.input_size}
        (directory / "lstm.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        meta = json.loads((directory / "lstm.json").read_text())
        model = cls(**meta["cfg"])
        model.encoder = CityEncoder(meta["cities"])
        model.mu, model.sd = np.array(meta["mu"]), np.array(meta["sd"])
        model.y_mean, model.y_std = np.array(meta["y_mean"]), np.array(meta["y_std"])
        model.net = TorchLSTM(meta["n_in"], meta["cfg"]["hidden"], len(TARGET_BASE))
        if (directory / "weights.pt").exists():
            model.net.load_state_dict(torch.load(directory / "weights.pt", weights_only=True))
        else:
            with np.load(directory / "weights.npz") as w:
                model.net.load_numpy_weights(w)
        return model
