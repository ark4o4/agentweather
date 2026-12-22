"""AQICN station reading, used to cross-check Open-Meteo's modelled AQI.

Uses the geo endpoint, so the nearest station is chosen automatically.
The station name and distance are kept so the report can document coverage.
"""
import logging
import os

import pandas as pd
import requests

from features.fetch import FetchError, _session

logger = logging.getLogger(__name__)

AQICN_URL = "https://api.waqi.info/feed/geo:{lat};{lon}/"


def parse_aqicn(payload: dict, city_name: str) -> pd.DataFrame:
    if payload.get("status") != "ok":
        raise FetchError(f"AQICN returned status {payload.get('status')}: {payload.get('data')}")
    data = payload["data"]
    aqi = pd.to_numeric(data.get("aqi"), errors="coerce")  # can be "-" when station is offline
    ts = pd.to_datetime(data.get("time", {}).get("iso"), utc=True, errors="coerce")
    if pd.isna(ts):
        ts = pd.Timestamp.now(tz="UTC")
    return pd.DataFrame([{
        "city": city_name,
        "timestamp": ts.floor("h"),
        "aqicn_aqi": aqi,
        "aqicn_station": data.get("city", {}).get("name"),
    }])


def fetch_aqicn(city: dict, token: str | None = None,
                session: requests.Session | None = None) -> pd.DataFrame:
    token = token or os.getenv("AQICN_TOKEN")
    if not token:
        raise FetchError("AQICN_TOKEN is not set")
    url = AQICN_URL.format(lat=city["latitude"], lon=city["longitude"])
    session = session or _session()
    try:
        resp = session.get(url, params={"token": token}, timeout=20)
        resp.raise_for_status()
        return parse_aqicn(resp.json(), city["name"])
    except (requests.RequestException, ValueError) as exc:
        logger.error("AQICN fetch failed for %s: %s", city["name"], exc)
        raise FetchError(f"AQICN failed for {city['name']}: {exc}") from exc
