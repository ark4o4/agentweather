import numpy as np
import pandas as pd

from features.engineer import (add_targets, add_wind_and_derived, build_features,
                               feature_columns, heat_index_c)
from features.fuse import fuse_sources
from features.impute import impute
from features.quality import DataQualityLog
from features.schema import RAW_COLS, TARGET_COLS


def make_raw(n=72, city="Miami", start="2026-12-01 00:00"):
    ts = pd.date_range(start, periods=n, freq="h", tz="UTC")
    df = pd.DataFrame({
        "city": city, "timestamp": ts,
        "temperature_c": 24 + 4 * np.sin(np.arange(n) / 24 * 2 * np.pi),
        "humidity_pct": 70.0, "precipitation_mm": 0.0, "rain_probability": 10.0,
        "wind_speed_kmh": 12.0, "wind_direction_deg": 90.0, "uv_index": 1.0,
        "aqi": 40.0, "pm2_5": 8.0, "pm10": 12.0, "ozone": 50.0, "no2": 9.0, "dust": 3.0,
        "source": "open-meteo",
    })
    return df


# ---------------- fuse ----------------
def test_fuse_one_row_per_city_timestamp_and_aqicn_diff():
    raw = make_raw(4)
    weather = raw[["city", "timestamp", "source"] + RAW_COLS[:7]]
    aq = raw[["city", "timestamp"] + RAW_COLS[7:]]
    ac = pd.DataFrame({"city": ["Miami"], "timestamp": [raw.timestamp.iloc[2]],
                       "aqicn_aqi": [55.0], "aqicn_station": ["Test"]})
    out = fuse_sources(weather, aq, ac)
    assert len(out) == 4 and not out.duplicated(["city", "timestamp"]).any()
    assert out.loc[2, "aqi_diff"] == 15.0
    assert out["aqi_diff"].isna().sum() == 3


def test_fuse_dedups_and_logs():
    raw = make_raw(3)
    dup = pd.concat([raw, raw.iloc[[1]]], ignore_index=True)
    dq = DataQualityLog()
    out = fuse_sources(dup[["city", "timestamp", "source"] + RAW_COLS[:7]], None, dq=dq)
    assert len(out) == 3 and len(dq) == 1


def test_fuse_openweather_fallback_when_primary_missing():
    raw = make_raw(3)
    ow = raw.iloc[[2]][["city", "timestamp", "source"] + RAW_COLS[:7]].copy()
    ow["source"] = "openweather"
    dq = DataQualityLog()
    out = fuse_sources(raw.iloc[:2][["city", "timestamp", "source"] + RAW_COLS[:7]],
                       None, weather_fallback=ow, dq=dq)
    assert len(out) == 3 and out.iloc[2]["source"] == "openweather"
    assert len(dq) == 1


def test_fuse_aqi_filled_from_aqicn_when_primary_missing():
    raw = make_raw(2)
    weather = raw[["city", "timestamp", "source"] + RAW_COLS[:7]]
    ac = pd.DataFrame({"city": ["Miami"], "timestamp": [raw.timestamp.iloc[1]],
                       "aqicn_aqi": [61.0], "aqicn_station": ["S"]})
    out = fuse_sources(weather, None, ac)
    assert out.loc[1, "aqi"] == 61.0


# ---------------- impute ----------------
def test_short_gap_linear_interpolation_and_flags():
    df = make_raw(10)
    df["temperature_c"] = np.arange(10, dtype=float)
    df.loc[4, "temperature_c"] = np.nan
    out = impute(df)
    assert out.loc[4, "temperature_c"] == 4.0
    assert bool(out.loc[4, "is_imputed"]) and out.loc[4, "n_imputed"] == 1
    assert not out.loc[3, "is_imputed"]


def test_precipitation_uses_forward_fill():
    df = make_raw(8)
    df["precipitation_mm"] = [0, 0, 2.0, np.nan, np.nan, 0, 0, 0]
    out = impute(df)
    assert out.loc[3, "precipitation_mm"] == 2.0 and out.loc[4, "precipitation_mm"] == 2.0


def test_medium_gap_uses_same_hour_yesterday():
    df = make_raw(72)
    expected = df.loc[30:39, "temperature_c"].copy() * 0 + df.loc[6:15, "temperature_c"].values
    df.loc[30:39, "temperature_c"] = np.nan  # 10h gap (> 3h, <= 24h)
    out = impute(df)
    assert np.allclose(out.loc[30:39, "temperature_c"].values, df.loc[6:15, "temperature_c"].values)
    assert expected.notna().all()


def test_long_gap_left_nan_and_logged():
    df = make_raw(120)
    df.loc[60:95, "temperature_c"] = np.nan  # 36h gap
    dq = DataQualityLog()
    out = impute(df, dq)
    assert out.loc[60:95, "temperature_c"].isna().all()
    assert (dq.to_frame()["issue"].str.contains("gap longer")).any()


def test_out_of_range_values_removed_then_filled():
    df = make_raw(10)
    df.loc[5, "humidity_pct"] = 150.0
    dq = DataQualityLog()
    out = impute(df, dq)
    assert out.loc[5, "humidity_pct"] == 70.0
    assert (dq.to_frame()["issue"].str.contains("outside physical range")).any()


def test_missing_timestamps_are_reindexed_and_filled():
    df = make_raw(10).drop(index=[4, 5]).reset_index(drop=True)
    out = impute(df)
    assert len(out) == 10
    assert out["temperature_c"].notna().all()
    assert out["is_imputed"].sum() == 2


def test_wind_direction_interpolates_across_north():
    df = make_raw(5)
    df["wind_direction_deg"] = [350.0, np.nan, 10.0, 10.0, 10.0]
    out = impute(df)
    d = out.loc[1, "wind_direction_deg"]
    assert min(d, 360 - d) < 1.0  # ~0/360, not 180


# ---------------- engineer ----------------
def test_heat_index_behaviour():
    hot = heat_index_c(pd.Series([32.0]), pd.Series([80.0]))[0]
    cool = heat_index_c(pd.Series([20.0]), pd.Series([80.0]))[0]
    assert hot > 32 + 5
    assert abs(cool - 20.0) < 1e-9


def test_targets_are_timestamp_aligned_and_last_24h_nan():
    df = impute(make_raw(72))
    out = build_features(df)
    t0 = out.loc[0, "timestamp"]
    later = out.loc[out["timestamp"] == t0 + pd.Timedelta(hours=24), "temperature_c"].iloc[0]
    assert out.loc[0, "target_temperature_c"] == later
    assert out.tail(24)["target_temperature_c"].isna().all()
    assert out.head(48)["target_temperature_c"].notna().all()


def test_targets_survive_gaps():
    df = add_wind_and_derived(impute(make_raw(72)))
    t0 = df.loc[0, "timestamp"]
    df = df.drop(index=[30]).reset_index(drop=True)  # hour 30 vanishes after imputation
    out = add_targets(df).set_index("timestamp")
    # the row whose t+24h is the missing hour gets NaN (never a misaligned value)
    assert np.isnan(out.loc[t0 + pd.Timedelta(hours=6), "target_temperature_c"])
    # rows after the gap stay correctly aligned
    t = t0 + pd.Timedelta(hours=10)
    assert out.loc[t, "target_temperature_c"] == out.loc[t + pd.Timedelta(hours=24), "temperature_c"]


def test_feature_set_has_no_leakage_columns():
    out = build_features(impute(make_raw(72)))
    feats = feature_columns(out)
    assert not any(c in feats for c in TARGET_COLS)
    assert "wind_direction_deg" not in feats and "aqi_diff" not in feats
    assert {"hour_sin", "heat_index_c", "wind_dir_sin", "temperature_c_mean_24h"} <= set(feats)


def test_implausible_hourly_rain_is_removed_logged_and_imputed():
    df = make_raw(10)
    df.loc[5, "precipitation_mm"] = 193.7           # the Orlando value seen in the real history
    dq = DataQualityLog()
    out = impute(df, dq)
    assert out.loc[5, "precipitation_mm"] == 0.0 and bool(out.loc[5, "is_imputed"])
    events = dq.to_frame()
    assert ((events["column"] == "precipitation_mm") & events["issue"].str.contains("outside physical range")).any()
