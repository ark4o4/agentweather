"""Fixed hazard rules for the Alert Agent (the thresholds the project documents and defends).

Each rule looks at the next-24-hours forecast curve of one city and returns the highest level reached:
advisory < warning < danger. Thresholds follow the US AQI categories, NWS heat-index categories and
common Florida practice; they are plain numbers here so they can be tuned in one place."""
from dataclasses import dataclass

import pandas as pd

LEVELS = ["advisory", "warning", "danger"]


@dataclass
class Finding:
    hazard: str
    level: str
    value: float
    time: pd.Timestamp
    threshold: float
    detail: str


# (column, 'max'|'min', [advisory, warning, danger] thresholds)
SIMPLE_RULES = {
    "air_quality": ("aqi", "max", [101, 151, 201], "US AQI"),
    "extreme_heat": ("heat_index_c", "max", [32.2, 39.4, 51.7], "heat index (°C)"),
    "cold": ("temperature_c", "min", [4.0, 0.0, -3.9], "temperature (°C)"),
    "uv": ("uv_index", "max", [8, 11, 13], "UV index"),
    "heavy_rain": ("precipitation_mm", "max", [2, 10, 25], "rain (mm/h)"),
    "wind": ("wind_speed_kmh", "max", [40, 62, 89], "wind speed (km/h)"),
}
RAIN_PROBABILITY_GATE = 70      # an 'advisory' for rain also needs a high chance of it
FIRE_WEATHER = {"rh_max": [30, 20], "wind_min": [25, 35]}


def _level_for(value: float, thresholds: list[float], ascending: bool) -> int:
    lvl = -1
    for i, t in enumerate(thresholds):
        if (value >= t) if ascending else (value <= t):
            lvl = i
    return lvl


def evaluate_city(curve: pd.DataFrame) -> list[Finding]:
    out: list[Finding] = []
    if curve.empty:
        return out
    for hazard, (col, mode, th, label) in SIMPLE_RULES.items():
        if col not in curve:
            continue
        series = curve[col].dropna()
        if series.empty:
            continue
        idx = series.idxmax() if mode == "max" else series.idxmin()
        v = float(series.loc[idx])
        lvl = _level_for(v, th, ascending=(mode == "max"))
        if hazard == "heavy_rain" and lvl == 0:
            if float(curve.get("rain_probability", pd.Series([0])).loc[idx]) < RAIN_PROBABILITY_GATE:
                lvl = -1
        if lvl >= 0:
            out.append(Finding(hazard, LEVELS[lvl], v, idx, th[lvl], f"{label} {mode} {v:.1f}"))
    if {"humidity_pct", "wind_speed_kmh"} <= set(curve.columns):          # low humidity + wind = fire weather
        for lvl in (1, 0):
            mask = (curve["humidity_pct"] <= FIRE_WEATHER["rh_max"][lvl]) & \
                   (curve["wind_speed_kmh"] >= FIRE_WEATHER["wind_min"][lvl])
            if mask.any():
                idx = curve.index[mask][0]
                out.append(Finding("fire_weather", LEVELS[lvl], float(curve.loc[idx, "humidity_pct"]), idx,
                                   FIRE_WEATHER["rh_max"][lvl],
                                   f"humidity {curve.loc[idx, 'humidity_pct']:.0f}% with wind "
                                   f"{curve.loc[idx, 'wind_speed_kmh']:.0f} km/h"))
                break
    return out


TITLES = {"air_quality": "Poor air quality", "extreme_heat": "Dangerous heat", "cold": "Cold weather",
          "uv": "Strong UV radiation", "heavy_rain": "Heavy rain", "wind": "Strong winds",
          "fire_weather": "Wildfire-prone conditions"}

GUIDANCE = {
    "air_quality": {"general_public": "reduce long or intense outdoor exercise",
                    "sensitive_groups": "people with asthma, heart or lung disease, children and older adults should stay indoors and keep medication close",
                    "outdoor_workers": "take frequent breaks indoors and wear a fitted N95 mask if exposure is unavoidable"},
    "extreme_heat": {"general_public": "drink water regularly, avoid the afternoon sun and never leave anyone in a parked car",
                     "sensitive_groups": "older adults, young children and people with chronic illness should stay in air conditioning",
                     "outdoor_workers": "follow a work-rest-water schedule, work in shade and watch coworkers for heat-illness signs"},
    "cold": {"general_public": "dress in layers and protect pipes and pets",
             "sensitive_groups": "check on older neighbours and keep indoor spaces heated safely",
             "outdoor_workers": "limit time outdoors, keep hands and feet dry and warm up regularly"},
    "uv": {"general_public": "use SPF 30+ sunscreen, a hat and sunglasses and seek shade around midday",
           "sensitive_groups": "fair-skinned people, children and anyone on photosensitising medication should avoid midday sun",
           "outdoor_workers": "wear long sleeves and a wide-brim hat, reapply sunscreen every two hours"},
    "heavy_rain": {"general_public": "allow extra travel time and avoid flooded roads",
                   "sensitive_groups": "people with mobility needs should plan trips around the rain",
                   "outdoor_workers": "secure equipment, avoid low-lying work areas and watch for lightning"},
    "wind": {"general_public": "secure loose outdoor items and take care driving high-sided vehicles",
             "sensitive_groups": "people who use mobility aids should avoid exposed areas",
             "outdoor_workers": "pause work at height and around cranes or scaffolding while gusts are strong"},
    "fire_weather": {"general_public": "avoid open flames and outdoor burning",
                     "sensitive_groups": "smoke can worsen breathing problems, so keep windows closed if smoke appears",
                     "outdoor_workers": "avoid spark-producing work and keep an eye on the surroundings"},
}


def template_alert(city: str, f: Finding) -> str:
    g = GUIDANCE[f.hazard]
    when = f.time.strftime("%a %H:%M UTC")
    return (f"{f.level.upper()} - {TITLES[f.hazard]} in {city}. Forecast reaches {f.detail} around {when} "
            f"(alert threshold {f.threshold:g}). General public: {g['general_public']}. "
            f"Sensitive groups: {g['sensitive_groups']}. Outdoor workers: {g['outdoor_workers']}.")
