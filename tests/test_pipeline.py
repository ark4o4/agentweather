from unittest.mock import patch

import numpy as np
import pandas as pd

from features import pipeline
from features.fetch import FetchError
from tests.test_fuse_impute_engineer import make_raw

CITIES = [{"name": "Miami", "latitude": 25.7, "longitude": -80.2, "timezone": "UTC"},
          {"name": "Tampa", "latitude": 27.9, "longitude": -82.4, "timezone": "UTC"}]


def _raw_for(city_name):
    now = pd.Timestamp.now(tz="UTC").floor("h")
    start = (now - pd.Timedelta(hours=95)).strftime("%Y-%m-%d %H:%M")
    return make_raw(120, city=city_name, start=start)  # includes 24 future hours


def fake_weather(city, **kw):
    return _raw_for(city["name"])[["city", "timestamp", "source"] + [
        "temperature_c", "humidity_pct", "precipitation_mm", "rain_probability",
        "wind_speed_kmh", "wind_direction_deg", "uv_index"]]


def fake_aq(city, **kw):
    return _raw_for(city["name"])[["city", "timestamp", "aqi", "pm2_5", "pm10", "ozone", "no2", "dust"]]


def fake_aqicn(city, **kw):
    now = pd.Timestamp.now(tz="UTC").floor("h")
    return pd.DataFrame({"city": [city["name"]], "timestamp": [now],
                         "aqicn_aqi": [47.0], "aqicn_station": ["Fake Station"]})


def test_pipeline_happy_path():
    with patch.object(pipeline, "fetch_open_meteo_weather", fake_weather), \
         patch.object(pipeline, "fetch_open_meteo_aq", fake_aq), \
         patch.object(pipeline, "fetch_aqicn", fake_aqicn):
        feats, dq = pipeline.run_feature_pipeline(CITIES)
    now = pd.Timestamp.now(tz="UTC").floor("h")
    assert set(feats["city"]) == {"Miami", "Tampa"}
    assert feats["timestamp"].max() <= now          # future hours dropped
    assert feats.tail(1)["target_temperature_c"].isna().all()
    assert feats["aqi_diff"].notna().sum() == 2


def test_pipeline_survives_open_meteo_outage_with_openweather_fallback():
    def boom(city, **kw):
        raise FetchError("simulated outage")

    def fake_ow(city, **kw):
        now = pd.Timestamp.now(tz="UTC").floor("h")
        return pd.DataFrame([{"city": city["name"], "timestamp": now, "temperature_c": 25.0,
                              "humidity_pct": 70, "precipitation_mm": 0.0,
                              "rain_probability": np.nan, "wind_speed_kmh": 10.0,
                              "wind_direction_deg": 100, "uv_index": np.nan,
                              "source": "openweather"}])

    with patch.object(pipeline, "fetch_open_meteo_weather", boom), \
         patch.object(pipeline, "fetch_open_meteo_aq", fake_aq), \
         patch.object(pipeline, "fetch_aqicn", boom), \
         patch.object(pipeline, "fetch_openweather", fake_ow):
        feats, dq = pipeline.run_feature_pipeline(CITIES)
    assert len(feats) > 0
    assert dq["issue"].str.contains("Open-Meteo weather failed").any()
    assert dq["issue"].str.contains("AQICN failed").any()
    assert (feats["source"] == "openweather").any()
