"""Explain the forecasts with SHAP and LIME.

    python -m training.explain --csv data/backfill.csv --registry hopsworks

SHAP : what drives each forecast overall, and for the newest hour of each city (in the metric's own units)
LIME : a second, independent opinion on those same newest forecasts

Only Ridge and Random Forest are explained: both see the same table of inputs. For a metric whose best model is
the LSTM or SARIMAX, the better of these two is explained instead, and the output says so.

Training calls this after every run. It is never allowed to break training."""
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import features.config
from features.schema import TARGET_BASE
from training.data import load_csv, model_inputs, split_train_val

logger = logging.getLogger(__name__)
EXPLAINABLE = ("ridge", "rf")
SAMPLE_ROWS = 150          # validation hours behind the overall SHAP ranking
LIME_SAMPLES = 2000
GROUP_NAMES = {"temperature_c": "Temperature", "humidity_pct": "Humidity", "precipitation_mm": "Rain", "precip_sum": "Rain",
               "rain_probability": "Chance of rain", "wind_speed_kmh": "Wind speed", "uv_index": "UV index",
               "aqi": "Air quality index", "pm2_5": "PM2.5", "pm10": "PM10", "ozone": "Ozone", "no2": "NO2", "dust": "Dust",
               "wind_dir_sin": "Wind direction", "wind_dir_cos": "Wind direction", "heat_index_c": "Feels-like temperature",
               "hour": "Time of day", "hour_sin": "Time of day", "hour_cos": "Time of day", "month": "Time of year",
               "month_sin": "Time of year", "month_cos": "Time of year", "day_of_year": "Time of year",
               "day_of_week": "Day of week"}


def group_of(feature: str) -> str:
    """temperature_c, temperature_c_mean_6h and temperature_c_diff_3h all belong to 'Temperature'."""
    if feature.startswith("city_"):
        return "City"
    base = pd.Series([feature]).str.replace(r"(_mean|_diff)?_\d+h$", "", regex=True)[0]
    return GROUP_NAMES.get(base, base)


def _columns(model) -> list[str]:
    return model.features + model.encoder.columns()


def _raw_inputs(model, rows: pd.DataFrame) -> np.ndarray:
    """Model inputs in real units, gaps filled the way the model fills them."""
    return model.pipeline[0].transform(model_inputs(rows, model.features, model.encoder))


def _predict_raw(model, X: np.ndarray) -> np.ndarray:
    return model.pipeline[-1].predict(model.pipeline[1].transform(X)) * model.y_std.to_numpy() + model.y_mean.to_numpy()


def shap_values(model, background: pd.DataFrame, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """SHAP values shaped (rows, features, targets) and base values (targets), in the units of each target."""
    import shap
    X = model.pipeline[1].transform(_raw_inputs(model, rows))
    est = model.pipeline[-1]
    if model.name == "rf":
        ex = shap.TreeExplainer(est)
        values = np.asarray(ex.shap_values(X, check_additivity=False))
        base = np.asarray(ex.expected_value, float)
    else:
        bg = model.pipeline[1].transform(_raw_inputs(model, background))
        parts = [shap.LinearExplainer((est.coef_[k], est.intercept_[k]), shap.maskers.Independent(bg, max_samples=len(bg))) for k in range(len(TARGET_BASE))]
        values = np.stack([np.asarray(p.shap_values(X)) for p in parts], axis=-1)
        base = np.array([float(p.expected_value) for p in parts])
    std = model.y_std.to_numpy()
    return values * std, base * std + model.y_mean.to_numpy()


def pick_models(champions: dict, rmse: dict, available: dict) -> dict[str, str]:
    """For each target the champion, or the better explainable family when the champion is a sequence model.
    `rmse` maps (family, target) to validation error."""
    out = {}
    for t in TARGET_BASE:
        fam = champions.get(t)
        if fam not in available:
            fam = min(available, key=lambda f: rmse.get((f, t), np.inf))
        out[t] = fam
    return out


def explain(models: dict, champions: dict, rmse: dict, train: pd.DataFrame, val: pd.DataFrame, newest: pd.DataFrame,
            report_dir: str | Path = "report", seed: int = 0) -> dict[str, pd.DataFrame]:
    """models: family -> fitted model.   newest: the latest row of each city."""
    from lime.lime_tabular import LimeTabularExplainer
    report_dir = Path(report_dir)
    available = {f: m for f, m in models.items() if f in EXPLAINABLE and m is not None}
    if not available:
        raise RuntimeError("neither Ridge nor Random Forest is available to explain")
    chosen = pick_models(champions, rmse, available)
    background = train.sample(min(500, len(train)), random_state=seed)
    sample = val.sample(min(SAMPLE_ROWS, len(val)), random_state=seed)
    overall, local, lime_rows = [], [], []

    for fam in sorted(set(chosen.values())):
        model = available[fam]
        cols = _columns(model)
        groups = pd.Index([group_of(c) for c in cols])
        targets = [t for t in TARGET_BASE if chosen[t] == fam]
        sv, _ = shap_values(model, background, sample)
        sv_new, base = shap_values(model, background, newest)
        X_new = _raw_inputs(model, newest)
        pred_new = _predict_raw(model, X_new)
        X_bg = _raw_inputs(model, train.sample(min(3000, len(train)), random_state=seed))
        lime = LimeTabularExplainer(X_bg, feature_names=cols, mode="regression", random_state=seed)

        for t in targets:
            k = TARGET_BASE.index(t)
            meta = {"target": t, "model": fam, "champion": champions.get(t, fam)}
            # add up the columns of a group first, then average: effects inside a group may cancel
            by_group = pd.DataFrame(sv[:, :, k]).T.groupby(groups).sum().T
            for name, v in by_group.abs().mean().sort_values(ascending=False).items():
                overall.append({**meta, "input": name, "mean_abs_shap": v})
            for i, (_, row) in enumerate(newest.iterrows()):
                where = {"city": row["city"], "origin_time": row["timestamp"].isoformat(), "forecast": pred_new[i, k]}
                g = pd.Series(sv_new[i, :, k]).groupby(groups).sum()
                for name, v in g.reindex(g.abs().sort_values(ascending=False).index).items():
                    local.append({**meta, **where, "typical": base[k], "input": name, "effect": v})
                e = lime.explain_instance(X_new[i], lambda X, k=k, m=model: _predict_raw(m, X)[:, k],
                                          num_features=8, num_samples=LIME_SAMPLES)
                label = next(iter(e.local_exp))
                for (rule, w), (j, _) in zip(e.as_list(label=label), e.local_exp[label]):
                    lime_rows.append({**meta, **where, "fit_r2": e.score, "input": groups[j], "rule": rule, "effect": w})

    out = {"shap_importance": pd.DataFrame(overall), "shap_newest": pd.DataFrame(local),
           "lime_newest": pd.DataFrame(lime_rows)}
    report_dir.mkdir(parents=True, exist_ok=True)
    for name, d in out.items():
        d.round(5).to_csv(report_dir / f"{name}.csv", index=False)
    _plot(out["shap_importance"], report_dir)
    return out


def _plot(imp: pd.DataFrame, report_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), layout="constrained")
    for ax, t in zip(axes.flat, TARGET_BASE):
        d = imp[imp["target"] == t].head(6)[::-1]
        ax.barh(d["input"], d["mean_abs_shap"], color="#257de0", height=0.6)
        ax.set_title(f"{t} ({d['model'].iloc[0]})", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("What moves each forecast (average SHAP effect, in the metric's units)")
    (report_dir / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(report_dir / "figures" / "shap_importance.png", dpi=120)
    plt.close(fig)


def newest_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values("timestamp").groupby("city").tail(1).sort_values("city")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/backfill.csv")
    p.add_argument("--registry", choices=["local", "hopsworks"], default="local")
    args = p.parse_args()
    from training.registry import HopsworksRegistry, LocalRegistry, model_name
    registry = HopsworksRegistry() if args.registry == "hopsworks" else LocalRegistry()
    doc = registry.load_champions()
    if not doc:
        raise SystemExit("No champions registered yet: run `python -m training.train` first")
    models = {f: registry.load(model_name(f))[0] for f in EXPLAINABLE}
    df = load_csv(args.csv)
    train, val = split_train_val(df)
    from training.data import eval_subset, targets_of
    rows = eval_subset(val)
    truth = targets_of(rows)
    rmse = {}
    for f, m in models.items():
        if m is not None:
            err = m.predict(df, rows) - truth
            rmse.update({(f, t): float(np.sqrt((err[t] ** 2).mean())) for t in TARGET_BASE})
    out = explain(models, doc["champions"], rmse, train, val, newest_rows(df))
    top = out["shap_importance"].groupby("target", sort=False).head(3)
    print(top[["target", "model", "champion", "input", "mean_abs_shap"]].round(3).to_string(index=False))
    print("\nsaved report/shap_importance.csv, shap_newest.csv, lime_newest.csv and figures/shap_importance.png")


if __name__ == "__main__":
    main()
