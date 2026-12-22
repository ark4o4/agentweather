from features.air_quality import parse_open_meteo_aq
from features.aqicn import parse_aqicn
from features.openweather import parse_openweather


def test_parse_open_meteo_aq():
    payload = {"hourly": {"time": ["2026-12-09T00:00"], "us_aqi": [42], "pm2_5": [8.1],
                          "pm10": [12.0], "ozone": [55.0], "nitrogen_dioxide": [9.0], "dust": [3.0]}}
    df = parse_open_meteo_aq(payload, "Miami")
    assert df.loc[0, "aqi"] == 42 and df.loc[0, "city"] == "Miami"


def test_parse_aqicn_ok_and_offline_station():
    ok = {"status": "ok", "data": {"aqi": 55, "time": {"iso": "2026-12-09T05:00:00-05:00"},
                                    "city": {"name": "Miami Test Station"}}}
    assert parse_aqicn(ok, "Miami").loc[0, "aqicn_aqi"] == 55
    offline = {"status": "ok", "data": {"aqi": "-", "time": {}, "city": {"name": "X"}}}
    assert parse_aqicn(offline, "Miami")["aqicn_aqi"].isna().all()


def test_parse_openweather_converts_wind_to_kmh():
    payload = {"dt": 1796800000, "main": {"temp": 25.0, "humidity": 70},
               "wind": {"speed": 5.0, "deg": 120}}
    df = parse_openweather(payload, "Miami")
    assert abs(df.loc[0, "wind_speed_kmh"] - 18.0) < 1e-9
