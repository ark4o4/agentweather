"""365-day historical backfill using the SAME pipeline as the hourly job.

    python -m features.backfill --probe                  # 10-second check of what history offers
    python -m features.backfill --days 365 --local-only --out data/backfill.csv
    python -m features.backfill --days 365               # also writes to the Feature Store

Sources (all Open-Meteo, no key needed):
  * Historical Forecast API  weather incl. rain probability + UV (closest to the live feed)
  * ERA5 archive             fallback weather (no rain probability / UV)
  * Air-quality API          US AQI, pollutants (and UV, as a fallback source)
Every fallback is logged to the data-quality log for the report.
"""
import argparse
import logging
from pathlib import Path
from datetime import date, timedelta

import pandas as pd

from features.air_quality import AQ_URL, AQ_VARS, parse_open_meteo_aq
from features.config import get_cities
from features.engineer import build_features, feature_columns
from features.fetch import WEATHER_VARS, FetchError, _session, parse_open_meteo_hourly
from features.fuse import fuse_sources
from features.impute import impute
from features.quality import DataQualityLog

logger = logging.getLogger(__name__)

HIST_WEATHER_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
NO_HISTORY_VARS = ("precipitation_probability", "uv_index")  # missing from the ERA5 archive


def date_chunks(start: date, end: date, chunk_days: int = 60) -> list[tuple[date, date]]:
    """Inclusive (start, end) date windows of at most chunk_days days."""
    out, cur = [], start
    while cur <= end:
        stop = min(cur + timedelta(days=chunk_days - 1), end)
        out.append((cur, stop))
        cur = stop + timedelta(days=1)
    return out


def _get(session, url: str, params: dict) -> dict:
    resp = session.get(url, params=params, timeout=60)
    if resp.status_code >= 400:
        raise FetchError(f"HTTP {resp.status_code} from {url}: {resp.text[:300]}")
    return resp.json()


def _base_params(city: dict, start: date, end: date) -> dict:
    return {"latitude": city["latitude"], "longitude": city["longitude"],
            "start_date": start.isoformat(), "end_date": end.isoformat(), "timezone": "UTC"}


def fetch_history_aq(city, start, end, session, extra_vars: tuple = ()) -> pd.DataFrame:
    params = {**_base_params(city, start, end), "hourly": ",".join(list(AQ_VARS) + list(extra_vars))}
    return parse_open_meteo_aq(_get(session, AQ_URL, params), city["name"])


def fetch_history_weather(city, start, end, session, dq: DataQualityLog | None = None,
                          allow_fallback: bool = True) -> pd.DataFrame:
    dq = dq if dq is not None else DataQualityLog()
    params = {**_base_params(city, start, end), "hourly": ",".join(WEATHER_VARS)}
    try:
        df = parse_open_meteo_hourly(_get(session, HIST_WEATHER_URL, params), city["name"])
    except FetchError as exc:
        if not allow_fallback:
            raise
        dq.record("backfill", f"Historical Forecast API failed: {exc}",
                  "fell back to ERA5 archive (no rain probability or UV)", city=city["name"])
        subset = [v for v in WEATHER_VARS if v not in NO_HISTORY_VARS]
        df = parse_open_meteo_hourly(
            _get(session, ARCHIVE_URL, {**params, "hourly": ",".join(subset)}), city["name"])

    if "uv_index" not in df.columns or df["uv_index"].isna().all():
        try:  # the air-quality API also publishes a UV index
            uv = fetch_history_aq(city, start, end, session, extra_vars=("uv_index",))[["timestamp", "uv_index"]]
            df = df.drop(columns=["uv_index"], errors="ignore").merge(uv, on="timestamp", how="left")
            dq.record("backfill", "UV index missing from weather history",
                      "filled from the Open-Meteo air-quality API", city=city["name"], column="uv_index")
        except FetchError as exc:
            dq.record("backfill", f"UV fallback failed: {exc}", "UV left missing", city=city["name"])
    return df


def run_backfill(days: int = 365, cities: list[dict] | None = None, chunk_days: int = 60,
                 session=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (features, data_quality_log, raw). Ends at yesterday (UTC); the hourly job covers today."""
    cities = cities or get_cities()
    session = session or _session()
    dq = DataQualityLog()
    end = pd.Timestamp.now(tz="UTC").date() - timedelta(days=1)
    start = end - timedelta(days=days - 1)
    weather, aq = [], []
    for city in cities:
        for s, e in date_chunks(start, end, chunk_days):
            logger.info("%s: fetching %s -> %s", city["name"], s, e)
            try:
                weather.append(fetch_history_weather(city, s, e, session, dq))
            except FetchError as exc:
                dq.record("backfill", f"weather chunk failed: {exc}",
                          "chunk skipped; gap handled by imputation", city=city["name"], detail=f"{s}->{e}")
            try:
                aq.append(fetch_history_aq(city, s, e, session))
            except FetchError as exc:
                dq.record("backfill", f"air-quality chunk failed: {exc}",
                          "chunk skipped; gap handled by imputation", city=city["name"], detail=f"{s}->{e}")
    cat = lambda f: pd.concat(f, ignore_index=True) if f else None
    fused = fuse_sources(cat(weather), cat(aq), None, None, dq)
    if fused.empty:
        raise RuntimeError("Backfill produced no data")
    clean = impute(fused, dq)
    return build_features(clean), dq.to_frame(), fused


def probe(city: dict | None = None) -> None:
    """Print which variables the history endpoints really return (3 days, one city)."""
    city = city or get_cities()[0]
    session, end = _session(), date.today() - timedelta(days=1)
    start = end - timedelta(days=2)
    print(f"Probing {city['name']} {start} -> {end}\n")
    for label, fn in (
        ("Historical Forecast API (weather)",
         lambda: fetch_history_weather(city, start, end, session, allow_fallback=False)),
        ("Air-quality API", lambda: fetch_history_aq(city, start, end, session, ("uv_index",))),
    ):
        try:
            df = fn()
            print(f"== {label}: {len(df)} rows")
            print(df.drop(columns=["city", "timestamp", "source"], errors="ignore").notna().sum().to_string(), "\n")
        except FetchError as exc:
            print(f"== {label}: FAILED -> {exc}\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--probe", action="store_true")
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--out", help="save the features to this CSV")
    args = p.parse_args()
    if args.probe:
        return probe()

    features, dq, raw = run_backfill(args.days)
    print(f"\nfeatures {features.shape} | model inputs {len(feature_columns(features))} | "
          f"imputed rows {int(features['is_imputed'].sum())} | data-quality events {len(dq)}")
    trainable = features.dropna(subset=[c for c in features.columns if c.startswith("target_")])
    print(f"rows with complete 24h targets (usable for training): {len(trainable)}")
    print(features.groupby("city").agg(rows=("timestamp", "size"), first=("timestamp", "min"),
                                       last=("timestamp", "max")))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(args.out, index=False)
        print("saved", args.out)
    if not args.local_only:
        from features.store import connect, write_all
        write_all(connect(), features, raw, dq, recent_hours=None)


if __name__ == "__main__":
    main()
