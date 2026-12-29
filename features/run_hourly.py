"""Hourly job (run by GitHub Actions): fetch -> clean -> features -> Feature Store -> agents.

    python -m features.run_hourly                    # features + Feature Store + agents
    python -m features.run_hourly --local-only       # no Feature Store (agents still run, models from the local registry)
    python -m features.run_hourly --no-agents        # features only
    python -m features.run_hourly --simulate-drift --dispatch    # demonstrate drift -> retraining end to end
"""
import argparse
import logging
import sys

from features.pipeline import run_feature_pipeline
from features.store import connect, connect_project, write_all


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--no-agents", action="store_true")
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--simulate-drift", action="store_true")
    p.add_argument("--dispatch", action="store_true", help="really ask GitHub to start a training run")
    p.add_argument("--force-report", action="store_true")
    p.add_argument("--registry", choices=["local", "hopsworks"], default=None)
    args = p.parse_args()

    features, dq, raw = run_feature_pipeline(return_raw=True)
    logging.info("Pipeline produced %d feature rows, %d data-quality events", len(features), len(dq))
    code, project = 0, None
    if not args.local_only:
        try:
            project = connect_project()
            write_all(project.get_feature_store(), features, raw, dq)
        except Exception:
            logging.exception("Feature Store write failed")
            code = 1
    if args.no_agents:
        return code

    from agents.mirror import mirror_to_feature_store
    from agents.run_agents import run_agents
    from training.registry import HopsworksRegistry, LocalRegistry
    kind = args.registry or ("local" if project is None else "hopsworks")
    try:
        registry = HopsworksRegistry(project) if kind == "hopsworks" else LocalRegistry()
        final, ctx = run_agents(features, registry, use_llm=not args.no_llm, simulate_drift=args.simulate_drift,
                                dispatch=args.dispatch, force_report=args.force_report)
        if final.get("status") != "ok":
            code = 1
        if project is not None:
            try:
                logging.info("Mirror to the Feature Store: %s",
                             mirror_to_feature_store(ctx.store, project.get_feature_store(),
                                                     ctx.cfg.mirror_every_hours, force=args.simulate_drift))
            except Exception:
                logging.exception("Mirroring agent logs failed (state/ files are unaffected)")
    except Exception:
        logging.exception("Agent run failed")
        code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
