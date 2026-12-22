from datetime import date

import numpy as np
import pandas as pd

from features import backfill
from features.fetch import WEATHER_VARS
from features.air_quality import AQ_VARS
from features.quality import DataQualityLog

CITY = {"name": "Miami", "latitude": 25.7, "longitude": -80.2, "timezone": "UTC"}


class Resp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self._p, self.text = status, payload, text

    def json(self):
        return self._p


def payload_for(params):
    idx = pd.date_range(params["start_date"], pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23), freq="h")
    hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in idx]}
    for v in params["hourly"].split(","):
        hourly[v] = list(np.full(len(idx), 5.0))
    return {"hourly": hourly}


class FakeSession:
    """historical_ok=False simulates the Historical Forecast API rejecting the request."""
    def __init__(self, historical_ok=True):
        self.historical_ok, self.calls = historical_ok, []

    def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        if "historical-forecast" in url and not self.historical_ok:
            return Resp(400, text='{"reason":"variable not available"}')
        return Resp(200, payload_for(params))


def test_date_chunks_cover_range_without_overlap():
    chunks = backfill.date_chunks(date(2026, 1, 1), date(2026, 3, 31), 60)
    assert chunks[0][0] == date(2026, 1, 1) and chunks[-1][1] == date(2026, 3, 31)
    for (_, e1), (s2, _) in zip(chunks, chunks[1:]):
        assert s2 == e1 + pd.Timedelta(days=1)
    assert all((e - s).days + 1 <= 60 for s, e in chunks)


def test_weather_history_primary_endpoint():
    df = backfill.fetch_history_weather(CITY, date(2026, 12, 1), date(2026, 12, 2), FakeSession())
    assert len(df) == 48 and df["uv_index"].notna().all() and df["rain_probability"].notna().all()


def test_weather_history_falls_back_to_archive_and_borrows_uv_from_aq():
    sess, dq = FakeSession(historical_ok=False), DataQualityLog()
    df = backfill.fetch_history_weather(CITY, date(2026, 12, 1), date(2026, 12, 2), sess, dq)
    assert any("archive" in u for u in sess.calls)
    assert df["uv_index"].notna().all()            # filled from the air-quality API
    assert "rain_probability" not in df or df["rain_probability"].isna().all()  # not in ERA5
    issues = " ".join(dq.to_frame()["issue"] + dq.to_frame()["action"])
    assert "ERA5" in issues and "air-quality" in issues


def test_run_backfill_builds_features_with_targets():
    feats, dq, raw = backfill.run_backfill(days=6, cities=[CITY], chunk_days=3, session=FakeSession())
    assert feats["city"].nunique() == 1 and feats["timestamp"].is_monotonic_increasing
    assert feats["target_temperature_c"].notna().sum() == len(feats) - 24
    assert len(raw) == len(feats)
