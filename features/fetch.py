"""Fetch raw weather data from Open-Meteo (primary source) for any configured city.

Every call is retried with backoff. Failures are logged and raised so the
caller (the pipeline) can switch to a fallback source and record the incident.
"""
import logging

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_VARS = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "humidity_pct",
    "precipitation": "precipitation_mm",
    "precipitation_probability": "rain_probability",
    "wind_speed_10m": "wind_speed_kmh",
    "wind_direction_10m": "wind_direction_deg",
    "uv_index": "uv_index",
}


class FetchError(Exception):
    """Raised when a source cannot be fetched after retries."""


def _session() -> requests.Session:
    retry = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def parse_open_meteo_hourly(payload: dict, city_name: str) -> pd.DataFrame:
    """Turn an Open-Meteo hourly JSON payload into a tidy DataFrame (UTC timestamps)."""
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise FetchError("Open-Meteo payload has no hourly data")

    df = pd.DataFrame(hourly).rename(columns=WEATHER_VARS)
    df["timestamp"] = pd.to_datetime(df.pop("time"), utc=True)
    df.insert(0, "city", city_name)
    df["source"] = "open-meteo"
    return df


def fetch_open_meteo_weather(
    city: dict,
    past_days: int = 1,
    forecast_days: int = 1,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch hourly weather for one city.

    past_days/forecast_days control the window. The hourly pipeline uses
    past_days=1 so recent hours are re-fetched and gaps can be repaired.
    Timestamps are requested in UTC to keep all sources aligned.
    """
    params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "hourly": ",".join(WEATHER_VARS),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }
    session = session or _session()
    try:
        resp = session.get(FORECAST_URL, params=params, timeout=20)
        resp.raise_for_status()
        df = parse_open_meteo_hourly(resp.json(), city["name"])
    except (requests.RequestException, ValueError) as exc:
        logger.error("Open-Meteo weather fetch failed for %s: %s", city["name"], exc)
        raise FetchError(f"Open-Meteo weather failed for {city['name']}: {exc}") from exc

    logger.info("Fetched %d hourly rows from Open-Meteo for %s", len(df), city["name"])
    return df


def fetch_all_cities(cities: list[dict], **kwargs) -> pd.DataFrame:
    """Fetch every city; one city failing must not stop the others."""
    frames = []
    for city in cities:
        try:
            frames.append(fetch_open_meteo_weather(city, **kwargs))
        except FetchError:
            continue  # already logged; fallback handled by the pipeline later
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
