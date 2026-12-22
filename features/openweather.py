"""OpenWeather current conditions, used only as a weather fallback.

It returns one current observation (not a series), so it can fill the latest
hour when Open-Meteo is down. UV is not in the free endpoint, so it stays NaN.
"""
import logging
import os

import pandas as pd
import requests

from features.fetch import FetchError, _session

logger = logging.getLogger(__name__)

OW_URL = "https://api.openweathermap.org/data/2.5/weather"


def parse_openweather(payload: dict, city_name: str) -> pd.DataFrame:
    try:
        ts = pd.to_datetime(payload["dt"], unit="s", utc=True).floor("h")
        return pd.DataFrame([{
            "city": city_name,
            "timestamp": ts,
            "temperature_c": payload["main"]["temp"],
            "humidity_pct": payload["main"]["humidity"],
            "precipitation_mm": payload.get("rain", {}).get("1h", 0.0),
            "rain_probability": float("nan"),
            "wind_speed_kmh": payload["wind"]["speed"] * 3.6,  # m/s -> km/h
            "wind_direction_deg": payload["wind"].get("deg"),
            "uv_index": float("nan"),
            "source": "openweather",
        }])
    except KeyError as exc:
        raise FetchError(f"OpenWeather payload missing field: {exc}") from exc


def fetch_openweather(city: dict, api_key: str | None = None,
                      session: requests.Session | None = None) -> pd.DataFrame:
    api_key = api_key or os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        raise FetchError("OPENWEATHER_API_KEY is not set")
    params = {"lat": city["latitude"], "lon": city["longitude"],
              "appid": api_key, "units": "metric"}
    session = session or _session()
    try:
        resp = session.get(OW_URL, params=params, timeout=20)
        resp.raise_for_status()
        return parse_openweather(resp.json(), city["name"])
    except (requests.RequestException, ValueError) as exc:
        logger.error("OpenWeather fetch failed for %s: %s", city["name"], exc)
        raise FetchError(f"OpenWeather failed for {city['name']}: {exc}") from exc
