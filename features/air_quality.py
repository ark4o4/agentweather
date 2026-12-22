"""Hourly air-quality data from Open-Meteo (primary AQI source)."""
import logging

import pandas as pd
import requests

from features.fetch import FetchError, _session

logger = logging.getLogger(__name__)

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

AQ_VARS = {
    "us_aqi": "aqi",
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "ozone": "ozone",
    "nitrogen_dioxide": "no2",
    "dust": "dust",
}


def parse_open_meteo_aq(payload: dict, city_name: str) -> pd.DataFrame:
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise FetchError("Open-Meteo air-quality payload has no hourly data")
    df = pd.DataFrame(hourly).rename(columns=AQ_VARS)
    df["timestamp"] = pd.to_datetime(df.pop("time"), utc=True)
    df.insert(0, "city", city_name)
    return df


def fetch_open_meteo_aq(city: dict, past_days: int = 1, forecast_days: int = 1,
                        session: requests.Session | None = None) -> pd.DataFrame:
    params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "hourly": ",".join(AQ_VARS),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }
    session = session or _session()
    try:
        resp = session.get(AQ_URL, params=params, timeout=20)
        resp.raise_for_status()
        df = parse_open_meteo_aq(resp.json(), city["name"])
    except (requests.RequestException, ValueError) as exc:
        logger.error("Open-Meteo AQ fetch failed for %s: %s", city["name"], exc)
        raise FetchError(f"Open-Meteo AQ failed for {city['name']}: {exc}") from exc
    logger.info("Fetched %d AQ rows for %s", len(df), city["name"])
    return df
