"""End-to-end feature pipeline: fetch -> fallback -> fuse -> impute -> engineer.

    python -m features.pipeline --dry-run          # prints a summary, writes nothing
    python -m features.pipeline --out data/f.csv   # also saves a CSV locally

Writing to the Hopsworks Feature Store is added in features/store.py.
"""
import argparse
import logging

import pandas as pd

from features.air_quality import fetch_open_meteo_aq
from features.aqicn import fetch_aqicn
from features.config import get_cities
from features.engineer import build_features, feature_columns
from features.fetch import FetchError, fetch_open_meteo_weather
from features.fuse import fuse_sources
from features.impute import impute
from features.openweather import fetch_openweather
from features.quality import DataQualityLog

logger = logging.getLogger(__name__)


def run_feature_pipeline(cities: list[dict] | None = None, past_days: int = 3,
                         horizon: int = 24, return_raw: bool = False):
    """Returns (features, data_quality_log), or (features, data_quality_log, raw) when
    return_raw=True. `raw` is the fused observations before imputation, stored as-is so
    the original data is never lost. Never raises because one source failed."""
    cities = cities or get_cities()
    dq = DataQualityLog()
    weather, aq, aqicn, ow = [], [], [], []

    for city in cities:
        name = city["name"]
        try:
            weather.append(fetch_open_meteo_weather(city, past_days=past_days, forecast_days=1))
        except FetchError as exc:
            dq.record("fetch", f"Open-Meteo weather failed: {exc}",
                      "switching to OpenWeather fallback", city=name)
            try:
                ow.append(fetch_openweather(city))
            except FetchError as exc2:
                dq.record("fetch", f"OpenWeather fallback failed: {exc2}",
                          "no weather for this city this run", city=name)
        try:
            aq.append(fetch_open_meteo_aq(city, past_days=past_days, forecast_days=1))
        except FetchError as exc:
            dq.record("fetch", f"Open-Meteo air quality failed: {exc}",
                      "AQI will come from AQICN if available", city=name)
        try:
            aqicn.append(fetch_aqicn(city))
        except FetchError as exc:
            dq.record("fetch", f"AQICN failed: {exc}", "cross-check skipped", city=name)

    cat = lambda frames: pd.concat(frames, ignore_index=True) if frames else None
    fused = fuse_sources(cat(weather), cat(aq), cat(aqicn), cat(ow), dq)
    if fused.empty:
        raise RuntimeError("All sources failed; nothing to process")

    # keep observations only: Open-Meteo's forecast_days=1 also returns future hours
    now = pd.Timestamp.now(tz="UTC").floor("h")
    fused = fused[fused["timestamp"] <= now]

    clean = impute(fused, dq)
    features = build_features(clean, horizon)
    if return_raw:
        return features, dq.to_frame(), fused.reset_index(drop=True)
    return features, dq.to_frame()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", help="optional CSV path for the features")
    args = p.parse_args()

    features, dq = run_feature_pipeline()
    print(f"\nfeatures: {features.shape}  |  model inputs: {len(feature_columns(features))}")
    print(features.groupby("city").agg(rows=("timestamp", "size"),
                                       first=("timestamp", "min"), last=("timestamp", "max")))
    print(f"imputed rows: {int(features['is_imputed'].sum())}  |  data-quality events: {len(dq)}")
    if args.out and not args.dry_run:
        features.to_csv(args.out, index=False)
        print("saved", args.out)


if __name__ == "__main__":
    main()
