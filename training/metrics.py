"""Evaluation: RMSE, MAE and R2 per metric, always next to the naive baseline."""
import numpy as np
import pandas as pd

from features.schema import TARGET_BASE
from training.data import targets_of


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) == 0:
        return {"n": 0, "rmse": np.nan, "mae": np.nan, "r2": np.nan}
    err = y_pred - y_true
    sst = ((y_true - y_true.mean()) ** 2).sum()
    return {"n": int(len(y_true)), "rmse": float(np.sqrt((err ** 2).mean())),
            "mae": float(np.abs(err).mean()),
            "r2": float(1 - (err ** 2).sum() / sst) if sst > 0 else np.nan}


def baseline_predictions(rows: pd.DataFrame) -> pd.DataFrame:
    """Naive baseline: the forecast for t+24h is the value 24h before that time = the value now."""
    return rows[TARGET_BASE].copy()


def evaluate(rows: pd.DataFrame, preds: pd.DataFrame, model: str) -> pd.DataFrame:
    """Long table: one line per (model, city, target), plus a pooled city='ALL' line."""
    truth = targets_of(rows)
    out = []
    for target in TARGET_BASE:
        out.append({"model": model, "city": "ALL", "target": target,
                    **regression_metrics(truth[target], preds[target])})
        for city, idx in rows.groupby("city").groups.items():
            out.append({"model": model, "city": city, "target": target,
                        **regression_metrics(truth.loc[idx, target], preds.loc[idx, target])})
    return pd.DataFrame(out)


def summarize(long_eval: pd.DataFrame, baseline: str = "baseline") -> pd.DataFrame:
    """Pooled table: per model and target, RMSE ratio vs baseline (below 1 = beats the baseline)."""
    pooled = long_eval[long_eval["city"] == "ALL"]
    base = pooled[pooled["model"] == baseline].set_index("target")
    rows = []
    for _, r in pooled.iterrows():
        b = base.loc[r["target"]]
        rows.append({**r.to_dict(), "baseline_rmse": b["rmse"], "baseline_mae": b["mae"],
                     "rmse_ratio": r["rmse"] / b["rmse"] if b["rmse"] else np.nan,
                     "beats_baseline": bool(r["rmse"] < b["rmse"])})
    return pd.DataFrame(rows).drop(columns=["city"])


def model_score(summary: pd.DataFrame, model: str) -> float:
    """One number per model: mean RMSE ratio vs the baseline across all targets (lower = better)."""
    s = summary[summary["model"] == model]
    return float(s["rmse_ratio"].mean()) if len(s) else float("inf")
