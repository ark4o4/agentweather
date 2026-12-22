"""Hourly job (run by GitHub Actions): fetch -> clean -> features -> Feature Store.

    python -m features.run_hourly               # full run, writes to Hopsworks
    python -m features.run_hourly --local-only  # same, but skips the Feature Store
"""
import argparse
import logging
import sys

from features.pipeline import run_feature_pipeline
from features.store import connect, write_all


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--local-only", action="store_true")
    args = p.parse_args()

    features, dq, raw = run_feature_pipeline(return_raw=True)
    logging.info("Pipeline produced %d feature rows, %d data-quality events", len(features), len(dq))
    if args.local_only:
        print(features.tail(3).T.head(12))
        return 0
    try:
        write_all(connect(), features, raw, dq)
    except Exception:
        logging.exception("Feature Store write failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
