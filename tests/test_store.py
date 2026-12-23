import pandas as pd

from features import store
from features.quality import DataQualityLog
from tests.test_fuse_impute_engineer import make_raw


class _Cfg:
    enabled = True


class FakeFG:
    def __init__(self, **kw):
        self.kw, self.inserted = kw, []
        self.name = kw.get("name")
        self.statistics_config, self.stats_updates = _Cfg(), 0

    def update_statistics_config(self):
        self.stats_updates += 1

    def insert(self, df, **kw):
        self.inserted.append((df, kw))


class FakeFS:
    def __init__(self):
        self.groups = {}

    def get_or_create_feature_group(self, **kw):
        return self.groups.setdefault(kw["name"], FakeFG(**kw))


def test_feature_groups_are_defined_with_keys_and_event_time():
    fs = FakeFS()
    store.get_feature_groups(fs)
    f = fs.groups["weather_features"].kw
    assert f["primary_key"] == ["city", "ts_epoch"] and f["event_time"] == "ts_epoch"
    assert fs.groups["raw_observations"].kw["event_time"] == "ts_epoch"
    assert fs.groups["data_quality_log"].kw["primary_key"] == ["event_id"]
    assert fs.groups["data_quality_log"].kw["event_time"] == "logged_epoch"
    assert all(g.kw["version"] == 2 for g in fs.groups.values())
    # never rely on the library default (DELTA is unavailable on Windows)
    assert all(g.kw["time_travel_format"] == "HUDI" for g in fs.groups.values())


def test_write_all_only_writes_recent_hours_and_all_three_groups():
    fs = FakeFS()
    raw = make_raw(120)
    dq = DataQualityLog()
    dq.record("fetch", "AQICN failed", "cross-check skipped", city="Miami")
    dq.record("impute", "missing values", "interpolate", city="Miami", column="aqi", count=2)
    counts = store.write_all(fs, raw, raw, dq.to_frame(), recent_hours=48)
    assert counts["features"] == 49 and counts["raw"] == 49 and counts["dq"] == 2
    assert len(fs.groups["weather_features"].inserted) == 1


def test_dq_for_store_has_unique_ids_and_safe_names():
    dq = DataQualityLog()
    for i in range(3):
        dq.record("impute", "missing values", "ffill", city="Miami", column="x", count=i)
    out = store.dq_for_store(dq.to_frame())
    assert out["event_id"].is_unique
    assert {"column_name", "n_affected", "event_id"} <= set(out.columns)
    assert "column" not in out.columns and "count" not in out.columns


def test_store_safe_removes_nulls_from_text_columns():
    df = pd.DataFrame({"City": ["A", "B"], "aqicn_station": [None, None], "v": [1.0, None]})
    out = store.store_safe(df)
    assert list(out.columns) == ["city", "aqicn_station", "v"]
    assert out["aqicn_station"].tolist() == ["", ""]


def test_empty_dq_is_skipped():
    fs = FakeFS()
    raw = make_raw(10)
    counts = store.write_all(fs, raw, raw, DataQualityLog().to_frame())
    assert counts["dq"] == 0 and fs.groups["data_quality_log"].inserted == []


def test_automatic_statistics_are_switched_off_for_every_group():
    fs = FakeFS()
    store.get_feature_groups(fs)
    for g in fs.groups.values():
        assert g.statistics_config.enabled is False and g.stats_updates == 1
        assert g.kw["statistics_config"] == {"enabled": False}


def test_statistics_failure_never_breaks_writing():
    class Boom(FakeFG):
        def update_statistics_config(self):
            raise RuntimeError("backend says no")

    class BoomFS(FakeFS):
        def get_or_create_feature_group(self, **kw):
            return self.groups.setdefault(kw["name"], Boom(**kw))

    raw = make_raw(10)
    counts = store.write_all(BoomFS(), raw, raw, DataQualityLog().to_frame())
    assert counts["features"] == 10


def test_event_time_is_an_integer_never_a_timestamp():
    """Regression: a timestamp-typed event_time crashed Hudi upserts (Instant -> Long)."""
    fs = FakeFS()
    raw = make_raw(5)
    dq = DataQualityLog()
    dq.record("fetch", "x", "y", city="Miami")
    store.write_all(fs, raw, raw, dq.to_frame(), recent_hours=None)
    sent = fs.groups["weather_features"].inserted[0][0]
    assert str(sent["ts_epoch"].dtype) == "int64"
    expected = int(raw["timestamp"].iloc[0].timestamp())
    assert int(sent["ts_epoch"].iloc[0]) == expected and sent["ts_epoch"].is_monotonic_increasing
    assert str(fs.groups["data_quality_log"].inserted[0][0]["logged_epoch"].dtype) == "int64"
    for g in fs.groups.values():
        frame = g.inserted[0][0]
        assert str(frame[g.kw["event_time"]].dtype) == "int64"
