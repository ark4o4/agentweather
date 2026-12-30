"""Train, compare against the naive baseline, register only improvements.

    python -m training.train --csv data/backfill.csv                  # all four families, local registry
    python -m training.train --source store --registry hopsworks      # what the daily GitHub job runs
    python -m training.train --csv data/backfill.csv --registry hopsworks
    python -m training.train --csv data/backfill.csv --families ridge,rf --quick
"""
import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from agents.drift_agent import build_reference
from features.backfill import run_backfill
from features.schema import TARGET_BASE, TARGET_COLS
from training.data import VAL_DAYS, eval_subset, load_csv, split_train_val
from training.lstm import LSTMModel
from training.metrics import baseline_predictions, evaluate, model_score, summarize
from training.models import ForestModel, RidgeModel, SarimaxModel
from training.registry import HopsworksRegistry, LocalRegistry, model_name

logger = logging.getLogger(__name__)

FAMILIES = {"ridge": RidgeModel, "rf": ForestModel, "sarimax": SarimaxModel, "lstm": LSTMModel}
QUICK = {"ridge": {}, "rf": dict(n_estimators=20, max_depth=8),
         "sarimax": dict(fit_days=10, window_hours=72, maxiter=15), "lstm": dict(hidden=12, epochs=3)}
PROMOTE_MARGIN = 1e-4   # a candidate must be better by at least this much (score units)


def load_training_frame(source: str, csv: str = "data/backfill.csv") -> pd.DataFrame:
    """Where the training data comes from.

    store   : the Hopsworks Feature Store (falls back to 'rebuild' if it cannot be read)
    rebuild : re-run the historical pipeline (same code as the hourly job) straight from the APIs
    csv     : a local file written by `python -m features.backfill --out ...`"""
    if source == "store":
        try:
            from features.store import connect, read_features
            df = read_features(connect())
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            missing = [c for c in TARGET_COLS if c not in df.columns]
            if missing or df.dropna(subset=TARGET_COLS).empty:
                raise RuntimeError(f"feature store frame unusable (missing {missing}, rows {len(df)})")
            logger.info("Training data read from the Feature Store: %d rows", len(df))
            return df.sort_values(["city", "timestamp"]).reset_index(drop=True)
        except Exception as exc:
            logger.warning("Feature Store read failed (%s); rebuilding from the source APIs instead", exc)
            source = "rebuild"
    if source == "rebuild":
        features, _, _ = run_backfill(365)
        return features
    return load_csv(csv)


def build_model(family: str, quick: bool = False):
    return FAMILIES[family](**(QUICK[family] if quick else {}))


def _score_of(long_eval: pd.DataFrame, label: str) -> float:
    return model_score(summarize(long_eval), label)


def run_training(df: pd.DataFrame, families: list[str], registry, quick: bool = False,
                 val_days: int = VAL_DAYS, report_dir: str | Path = "report") -> dict:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    train, val = split_train_val(df, val_days)
    rows = eval_subset(val)
    logger.info("train rows %d | validation origins %d (%s -> %s)", len(train), len(rows),
                rows["timestamp"].min(), rows["timestamp"].max())

    base_long = evaluate(rows, baseline_predictions(rows), "baseline")
    long_parts, cand, cand_preds = [base_long], {}, {}
    for fam in families:
        t0 = time.time()
        model = build_model(fam, quick).fit(train)
        preds = model.predict(df, rows)
        cand[fam], cand_preds[fam] = model, preds
        long_parts.append(evaluate(rows, preds, fam))
        logger.info("%-8s trained + evaluated in %.0fs", fam, time.time() - t0)
    long_all = pd.concat(long_parts, ignore_index=True)
    summary = summarize(long_all)

    # ---- promotion: replace the registered model only when the new one is better on THIS validation set
    decisions, current_long, current_preds, in_use = [], [base_long], {}, {}
    for fam in families:
        name, cand_score = model_name(fam), _score_of(long_all, fam)
        incumbent, _ = registry.load(name)
        inc_score, inc_preds = np.inf, None
        if incumbent is not None:
            inc_preds = incumbent.predict(df, rows)
            inc_score = _score_of(pd.concat([base_long, evaluate(rows, inc_preds, fam)]), fam)
        if incumbent is None or cand_score < inc_score - PROMOTE_MARGIN:
            per_target = summary[summary["model"] == fam].set_index("target")["rmse_ratio"].to_dict()
            version = registry.register(name, cand[fam], cand_score, per_target)
            decision, use_preds, in_use[fam] = f"promoted to v{version}", cand_preds[fam], cand[fam]
        else:
            decision, use_preds, in_use[fam] = f"kept incumbent v{registry.latest_version(name)}", inc_preds, incumbent
        current_preds[fam] = use_preds
        current_long.append(evaluate(rows, use_preds, fam))
        decisions.append({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": name,
                          "candidate_score": round(cand_score, 4),
                          "incumbent_score": None if incumbent is None else round(inc_score, 4),
                          "beats_naive_baseline": bool(cand_score < 1), "decision": decision})
        logger.info("%s: candidate %.3f vs incumbent %s -> %s", name, cand_score,
                    "none" if incumbent is None else f"{inc_score:.3f}", decision)

    # ---- champions: for each target, the best of the currently registered models
    current = pd.concat(current_long, ignore_index=True)
    cur_summary = summarize(current)
    champions = {}
    for target in TARGET_BASE:
        s = cur_summary[(cur_summary["target"] == target) & (cur_summary["model"] != "baseline")]
        champions[target] = s.sort_values("rmse").iloc[0]["model"]
    scores = {fam: round(model_score(cur_summary, fam), 4) for fam in families}
    pooled = cur_summary.set_index(["model", "target"])
    val_rmse = {t: float(pooled.loc[(champions[t], t), "rmse"]) for t in TARGET_BASE}
    base_rmse = {t: float(pooled.loc[("baseline", t), "rmse"]) for t in TARGET_BASE}
    champ_doc = {"champions": champions, "scores": scores, "trained_at": datetime.now(timezone.utc).isoformat(),
                 "validation_window": [str(rows["timestamp"].min()), str(rows["timestamp"].max())],
                 "families": families, "validation_rmse": val_rmse, "baseline_rmse": base_rmse,
                 "drift_reference": build_reference(train)}      # what the Drift Agent compares live data with
    registry.save_champions(champ_doc)

    _write_reports(report_dir, long_all, summary, cur_summary, decisions, champ_doc, cand.get("rf"))
    try:                                        # explanations are a bonus: they may never break training
        from training.explain import explain, newest_rows
        t0 = time.time()
        explain(in_use, champions, pooled["rmse"].to_dict(), train, val, newest_rows(df), report_dir)
        logger.info("SHAP and LIME explanations written in %.0fs", time.time() - t0)
    except Exception as exc:
        logger.warning("Explanations skipped: %s: %s", type(exc).__name__, exc)
    try:
        from training.alert_quality import write_alert_quality
        t0 = time.time()
        q = write_alert_quality(in_use, champions, df, val, report_dir)
        logger.info("Alert quality on the validation period (%.0fs):\n%s", time.time() - t0, q.to_string(index=False))
    except Exception as exc:
        logger.warning("Alert quality skipped: %s: %s", type(exc).__name__, exc)
    return {"summary": summary, "long": long_all, "decisions": decisions, "champions": champ_doc}


# ---------------------------------------------------------------------------- reports
def _write_reports(report_dir: Path, long_all, summary, cur_summary, decisions, champ_doc, rf_model):
    summary.to_csv(report_dir / "model_comparison.csv", index=False)
    long_all[long_all["city"] != "ALL"].to_csv(report_dir / "model_comparison_by_city.csv", index=False)
    log = pd.DataFrame(decisions)
    path = report_dir / "model_registry_log.csv"
    log.to_csv(path, mode="a", header=not path.exists(), index=False)
    (report_dir / "champions.json").write_text(json.dumps(champ_doc, indent=2))
    if rf_model is not None and hasattr(rf_model, "feature_importances"):
        rf_model.feature_importances().head(25).rename("importance").to_csv(report_dir / "rf_feature_importance.csv")

    models = [m for m in summary["model"].unique() if m != "baseline"]
    lines = ["# Model comparison (validation set, pooled over all cities)\n",
             "RMSE per target. **Bold** = best model for that target. 'vs base' is the RMSE change relative to the "
             "naive baseline (negative = better than the baseline).\n",
             "| Target | Baseline | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for t in TARGET_BASE:
        s = summary[summary["target"] == t].set_index("model")
        best = s.drop("baseline")["rmse"].idxmin()
        cells = []
        for m in models:
            r = s.loc[m]
            txt = f"{r['rmse']:.3f} ({(r['rmse_ratio'] - 1) * 100:+.0f}%)"
            cells.append(f"**{txt}**" if m == best else txt)
        lines.append(f"| {t} | {s.loc['baseline', 'rmse']:.3f} | " + " | ".join(cells) + " |")
    lines += ["", "## Overall score (mean RMSE ratio vs baseline; below 1.00 beats the baseline)\n"]
    for m in models:
        lines.append(f"- **{m}**: {model_score(summary, m):.3f}")
    lines += ["", "## Registry decisions\n", "| Model | Candidate score | Incumbent score | Decision |", "|---|---|---|---|"]
    for d in decisions:
        lines.append(f"| {d['model']} | {d['candidate_score']} | {d['incumbent_score']} | {d['decision']} |")
    lines += ["", "## Champions (best family per target)\n"] + [f"- {t}: **{f}**" for t, f in champ_doc["champions"].items()]
    worse = summary[(summary["model"] != "baseline") & (~summary["beats_baseline"])]
    if len(worse):
        lines += ["", "## Where a model did NOT beat the naive baseline (reported honestly)\n"]
        lines += [f"- {r['model']} on {r['target']}: RMSE {r['rmse']:.3f} vs baseline {r['baseline_rmse']:.3f}"
                  for _, r in worse.iterrows()]
    (report_dir / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _plot(report_dir, summary)


def _plot(report_dir: Path, summary: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = [m for m in summary["model"].unique() if m != "baseline"]
    x, w = np.arange(len(TARGET_BASE)), 0.8 / max(1, len(models))
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    for k, m in enumerate(models):
        s = summary[summary["model"] == m].set_index("target").reindex(TARGET_BASE)
        ax.bar(x + k * w - 0.4 + w / 2, s["rmse_ratio"], w, label=m)
    ax.axhline(1.0, color="black", ls="--", lw=1, label="naive baseline")
    ax.set_xticks(x, TARGET_BASE, rotation=30, ha="right")
    ax.set_ylabel("RMSE relative to naive baseline (lower is better)")
    ax.set_title("Model comparison on the validation set")
    ax.legend()
    fig.savefig(report_dir / "figures" / "model_comparison.png" if (report_dir / "figures").exists()
                else report_dir / "model_comparison.png", dpi=130)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["csv", "store", "rebuild"], default="csv")
    p.add_argument("--csv", default="data/backfill.csv")
    p.add_argument("--families", default=",".join(FAMILIES))
    p.add_argument("--registry", choices=["local", "hopsworks"], default="local")
    p.add_argument("--quick", action="store_true", help="tiny models, for smoke tests")
    args = p.parse_args()
    registry = HopsworksRegistry() if args.registry == "hopsworks" else LocalRegistry()
    out = run_training(load_training_frame(args.source, args.csv), args.families.split(","), registry,
                       quick=args.quick)
    print((Path("report") / "model_comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
