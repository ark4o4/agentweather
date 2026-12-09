import pytest

from features.fetch import FetchError, parse_open_meteo_hourly

PAYLOAD = {
    "hourly": {
        "time": ["2026-12-09T00:00", "2026-12-09T01:00"],
        "temperature_2m": [24.1, 23.8],
        "relative_humidity_2m": [80, 82],
        "precipitation": [0.0, 0.2],
        "precipitation_probability": [10, 40],
        "wind_speed_10m": [12.5, 14.0],
        "wind_direction_10m": [90, 100],
        "uv_index": [0.0, 0.0],
    }
}


def test_parse_columns_and_rows():
    df = parse_open_meteo_hourly(PAYLOAD, "Miami")
    assert len(df) == 2
    assert {"city", "timestamp", "temperature_c", "humidity_pct", "precipitation_mm",
            "rain_probability", "wind_speed_kmh", "wind_direction_deg", "uv_index",
            "source"} <= set(df.columns)
    assert df["city"].iloc[0] == "Miami"
    assert str(df["timestamp"].dt.tz) == "UTC"


def test_parse_empty_payload_raises():
    with pytest.raises(FetchError):
        parse_open_meteo_hourly({}, "Miami")
