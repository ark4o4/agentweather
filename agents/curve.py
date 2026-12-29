"""Turn the Forecast Ledger into 'the next 24 hours' for a city.

Every hourly run adds the forecast for 24h ahead of that hour. So the forecasts for the coming 24
hours were issued over the past 24 hours: the curve is the newest forecast for each future hour."""
import numpy as np
import pandas as pd

from features.engineer import heat_index_c

DRY_CHANCE_PCT = 15     # below this chance of rain ...
DRY_AMOUNT_MM = 1.0     # ... an hourly amount under this is model noise, not rain


def latest_curve(ledger: pd.DataFrame, city: str, now: pd.Timestamp, horizon_hours: int = 24) -> pd.DataFrame:
    d = ledger[ledger["city"] == city]
    d = d[(d["forecast_for"] > now) & (d["forecast_for"] <= now + pd.Timedelta(hours=horizon_hours))]
    if d.empty:
        return pd.DataFrame()
    d = d.sort_values("origin_time").drop_duplicates(["forecast_for", "target"], keep="last")
    wide = d.pivot(index="forecast_for", columns="target", values="value").sort_index()
    wide = make_rain_consistent(wide)
    if {"wind_dir_sin", "wind_dir_cos"} <= set(wide.columns):
        wide["wind_direction_deg"] = np.degrees(np.arctan2(wide["wind_dir_sin"], wide["wind_dir_cos"])) % 360
    if {"temperature_c", "humidity_pct"} <= set(wide.columns):
        wide["heat_index_c"] = heat_index_c(wide["temperature_c"], wide["humidity_pct"])
    return wide


def make_rain_consistent(wide: pd.DataFrame) -> pd.DataFrame:
    """Rain amount and rain chance come from different models, and the amount model never says exactly 0.
    When the chance is low AND the amount is small, treat the hour as dry; otherwise 24 tiny amounts add up
    to a rain total that contradicts the forecast chance. Larger amounts are always kept."""
    if {"precipitation_mm", "rain_probability"} <= set(wide.columns):
        dry = (wide["rain_probability"] < DRY_CHANCE_PCT) & (wide["precipitation_mm"] < DRY_AMOUNT_MM)
        wide["precipitation_mm"] = wide["precipitation_mm"].mask(dry, 0.0)
    return wide


def prevailing_wind_deg(curve: pd.DataFrame) -> float:
    """Average direction on the circle (a plain mean of 350 and 10 degrees would wrongly give 180)."""
    return float(np.degrees(np.arctan2(curve["wind_dir_sin"].mean(), curve["wind_dir_cos"].mean())) % 360)


COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def compass(deg: float) -> str:
    return COMPASS[int(((deg % 360) + 22.5) // 45) % 8]


def aqi_category(aqi: float) -> str:
    for hi, name in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"), (200, "Unhealthy"),
                     (300, "Very unhealthy")]:
        if aqi <= hi:
            return name
    return "Hazardous"
