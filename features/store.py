"""Hopsworks Feature Store access: connect, create feature groups, write, read.

Feature groups (all version 2):
  weather_features   engineered features + 24h targets   key (city, ts_epoch)
  raw_observations   fused observations BEFORE imputation key (city, ts_epoch)
  data_quality_log   every gap / fallback / correction    key (event_id)

Why ts_epoch: Hopsworks' Hudi engine orders rows by the group's event_time column. With a
timestamp-typed column it crashed on every upsert of an existing row (java.time.Instant cannot
be cast to java.lang.Long). An integer event time (epoch seconds) avoids that; the original
timestamp column is still stored as ordinary data.

Writes are upserts, so re-running an hour is safe (idempotent).
"""
import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)

FG_FEATURES = ("weather_features", 2)
FG_RAW = ("raw_observations", 2)
FG_DQ = ("data_quality_log", 2)

# Hopsworks 5.x silently defaults to DELTA, whose library is not installed on Windows.
# HUDI supports primary-key upserts and behaves the same on Windows and the Linux CI runner.
TIME_TRAVEL = "HUDI"

RECENT_HOURS = 48  # each hourly run rewrites the last 48h: repairs imputations, fills new targets


def connect_project():
    """Log in with HOPSWORKS_API_KEY (and HOPSWORKS_PROJECT if you have several projects)."""
    import hopsworks  # imported lazily so tests and local runs don't need it

    key = os.getenv("HOPSWORKS_API_KEY")
    if not key:
        raise RuntimeError("HOPSWORKS_API_KEY is not set")
    project = os.getenv("HOPSWORKS_PROJECT") or None
    logger.info("Connecting to Hopsworks (project=%s)", project or "default")
    return hopsworks.login(api_key_value=key, project=project)


def connect():
    return connect_project().get_feature_store()


def store_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Make a frame safe to write: lowercase names, no all-null object columns."""
    out = df.copy()
    out.columns = [c.lower() for c in out.columns]
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].fillna("").astype(str)
    return out


def _epoch_seconds(ts: pd.Series) -> pd.Series:
    """UTC timestamps -> integer epoch seconds (unit-safe for ns/us/s resolutions)."""
    ts = pd.to_datetime(ts, utc=True)
    return ((ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")


def series_for_store(df: pd.DataFrame) -> pd.DataFrame:
    """Frame for weather_features / raw_observations: adds the integer event time."""
    out = store_safe(df)
    out["ts_epoch"] = _epoch_seconds(out["timestamp"])
    return out


def dq_for_store(dq: pd.DataFrame) -> pd.DataFrame:
    """Rename reserved-looking columns and add a unique event_id primary key."""
    out = dq.rename(columns={"column": "column_name", "count": "n_affected"}).copy()
    out["n_affected"] = pd.to_numeric(out["n_affected"], errors="coerce").fillna(0).astype("int64")
    stamp = pd.to_datetime(out["logged_at"], utc=True).dt.strftime("%Y%m%dT%H%M%S%f")
    out["event_id"] = stamp + "-" + out.index.astype(str)
    out["logged_epoch"] = _epoch_seconds(out["logged_at"])
    return store_safe(out)


def _recent(df: pd.DataFrame, hours: int) -> pd.DataFrame:
    if df.empty:
        return df
    return df[df["timestamp"] >= df["timestamp"].max() - pd.Timedelta(hours=hours)]


def _disable_statistics(fg) -> None:
    """Stop Hopsworks launching a '<group>_compute_stats' Spark job after every write.
    We compute our own drift statistics, so the automatic ones only burn free-tier CPU."""
    try:
        cfg = getattr(fg, "statistics_config", None)
        if cfg is not None and getattr(cfg, "enabled", False):
            cfg.enabled = False
            fg.update_statistics_config()
            logger.info("Disabled automatic statistics for %s", fg.name)
    except Exception as exc:  # never let this housekeeping break a data write
        logger.warning("Could not disable statistics for %s: %s", getattr(fg, "name", "?"), exc)


def get_feature_groups(fs) -> dict:
    groups = _get_or_create_groups(fs)
    for fg in groups.values():
        _disable_statistics(fg)
    return groups


def _get_or_create_groups(fs) -> dict:
    return {
        "features": fs.get_or_create_feature_group(
            name=FG_FEATURES[0], version=FG_FEATURES[1],
            description="Hourly weather and air-quality features with 24h-ahead targets",
            primary_key=["city", "ts_epoch"], event_time="ts_epoch", online_enabled=False,
            time_travel_format=TIME_TRAVEL, statistics_config={"enabled": False}),
        "raw": fs.get_or_create_feature_group(
            name=FG_RAW[0], version=FG_RAW[1],
            description="Fused raw observations before imputation",
            primary_key=["city", "ts_epoch"], event_time="ts_epoch", online_enabled=False,
            time_travel_format=TIME_TRAVEL, statistics_config={"enabled": False}),
        "dq": fs.get_or_create_feature_group(
            name=FG_DQ[0], version=FG_DQ[1],
            description="Data-quality events: gaps, fallbacks, corrections",
            primary_key=["event_id"], event_time="logged_epoch", online_enabled=False,
            time_travel_format=TIME_TRAVEL, statistics_config={"enabled": False}),
    }


def write_all(fs, features: pd.DataFrame, raw: pd.DataFrame, dq: pd.DataFrame,
              recent_hours: int | None = RECENT_HOURS) -> dict:
    """Upsert features, raw observations and the data-quality log. Returns row counts."""
    groups = get_feature_groups(fs)
    f = _recent(features, recent_hours) if recent_hours else features
    r = _recent(raw, recent_hours) if recent_hours else raw
    counts = {}
    for name, frame in (("features", f), ("raw", r)):
        if len(frame):
            groups[name].insert(series_for_store(frame), wait=False)
        counts[name] = len(frame)
    if len(dq):
        groups["dq"].insert(dq_for_store(dq), wait=False)
    counts["dq"] = len(dq)
    logger.info("Wrote to Hopsworks: %s", counts)
    return counts


def read_features(fs, start_time=None) -> pd.DataFrame:
    fg = fs.get_feature_group(FG_FEATURES[0], version=FG_FEATURES[1])
    df = fg.read() if start_time is None else fg.read(start_time=start_time)
    return df.sort_values(["city", "timestamp"]).reset_index(drop=True)


def upsert_frame(fs, name: str, version: int, df: pd.DataFrame, primary_key: list[str], event_time: str,
                 description: str) -> None:
    """Create the group if needed (Hudi, no automatic statistics) and upsert `df` into it."""
    fg = fs.get_or_create_feature_group(
        name=name, version=version, description=description, primary_key=primary_key, event_time=event_time,
        online_enabled=False, time_travel_format=TIME_TRAVEL, statistics_config={"enabled": False})
    _disable_statistics(fg)
    fg.insert(store_safe(df), wait=False)
