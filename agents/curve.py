"""Turn the Forecast Ledger into 'the next 24 hours' for a city.

Every hourly run adds the forecast for 24h ahead of that hour. So the forecasts for the coming 24
hours were issued over the past 24 hours: the curve is the newest forecast for each future hour."""
import numpy as np
import pandas as pd

from features.engineer import heat_index_c


def latest_curve(ledger: pd.DataFrame, city: str, now: pd.Timestamp, horizon_hours: int = 24) -> pd.DataFrame:
    d = ledger[ledger["city"] == city]
    d = d[(d["forecast_for"] > now) & (d["forecast_for"] <= now + pd.Timedelta(hours=horizon_hours))]
    if d.empty:
        return pd.DataFrame()
    d = d.sort_values("origin_time").drop_duplicates(["forecast_for", "target"], keep="last")
    wide = d.pivot(index="forecast_for", columns="target", values="value").sort_index()
    if {"wind_dir_sin", "wind_dir_cos"} <= set(wide.columns):
        wide["wind_direction_deg"] = np.degrees(np.arctan2(wide["wind_dir_sin"], wide["wind_dir_cos"])) % 360
    if {"temperature_c", "humidity_pct"} <= set(wide.columns):
        wide["heat_index_c"] = heat_index_c(wide["temperature_c"], wide["humidity_pct"])
    return wide


COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def compass(deg: float) -> str:
    return COMPASS[int(((deg % 360) + 22.5) // 45) % 8]


def aqi_category(aqi: float) -> str:
    for hi, name in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"), (200, "Unhealthy"),
                     (300, "Very unhealthy")]:
        if aqi <= hi:
            return name
    return "Hazardous"
