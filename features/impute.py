"""Imputation and validation. Full rationale: docs/imputation_strategy.md.

Order of operations per city:
  1. Reindex to a complete hourly grid (missing timestamps become empty rows).
  2. Remove physically impossible values (set to NaN, logged).
  3. Fill remaining gaps with a cascade:
        gap <= 3h   -> linear interpolation (continuous vars) or forward-fill
                       (precipitation, rain probability); wind direction is
                       interpolated on its sin/cos components so 350 -> 10 works.
        gap <= 24h  -> value from the same hour the previous day (seasonal)
        gap  > 24h  -> left as NaN and logged (row excluded from training)
  4. Flag imputed rows (n_imputed, is_imputed) so models and the report can see them.
"""
import numpy as np
import pandas as pd

from features.quality import DataQualityLog
from features.schema import KEY, RAW_COLS, to_utc_ns

SHORT_GAP = 3
MAX_GAP = 24

BOUNDS = {
    "temperature_c": (-30, 55), "humidity_pct": (0, 100), "precipitation_mm": (0, 300),
    "rain_probability": (0, 100), "wind_speed_kmh": (0, 300), "wind_direction_deg": (0, 360),
    "uv_index": (0, 20), "aqi": (0, 500), "pm2_5": (0, 1000), "pm10": (0, 2000),
    "ozone": (0, 1000), "no2": (0, 1000), "dust": (0, 2000),
}
CONTINUOUS = ["temperature_c", "humidity_pct", "wind_speed_kmh", "uv_index",
              "aqi", "pm2_5", "pm10", "ozone", "no2", "dust"]
PERSISTENCE = ["precipitation_mm", "rain_probability"]


def _gap_lengths(isna: pd.Series) -> pd.Series:
    """For every NaN, the length of the consecutive NaN run it belongs to."""
    groups = (~isna).cumsum()
    lens = isna.groupby(groups).transform("sum")
    return lens.where(isna, 0)


def _impute_series(s: pd.Series, kind: str) -> tuple[pd.Series, pd.Series]:
    """Return (filled series, method label per row; '' where untouched)."""
    s = s.astype("float64")
    method = pd.Series("", index=s.index, dtype="object")
    isna = s.isna()
    if not isna.any() or isna.all():
        return s, method

    gaps = _gap_lengths(isna)
    if kind == "persistence":
        candidate, label = s.ffill(), "ffill"
    else:
        candidate, label = s.interpolate(method="linear", limit_area="inside").ffill(), "interpolate"

    out = s.copy()
    short = isna & (gaps <= SHORT_GAP) & candidate.notna()
    out[short] = candidate[short]
    method[short] = label

    seasonal = out.shift(24)
    medium = isna & out.isna() & (gaps <= MAX_GAP) & seasonal.notna()
    out[medium] = seasonal[medium]
    method[medium] = "seasonal_24h"
    return out, method


def impute(df: pd.DataFrame, dq: DataQualityLog | None = None) -> pd.DataFrame:
    dq = dq if dq is not None else DataQualityLog()
    df = df.copy()
    df["timestamp"] = to_utc_ns(df["timestamp"])
    frames = []

    for city, g in df.groupby("city", sort=False):
        g = (g.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
              .set_index("timestamp"))
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq="h")
        missing_ts = full_idx.difference(g.index)
        if len(missing_ts):
            dq.record("impute", "missing hourly timestamps", "added empty rows for imputation",
                      city=city, count=len(missing_ts),
                      detail=f"{missing_ts.min()} -> {missing_ts.max()}")
        g = g.reindex(full_idx)
        g.index.name = "timestamp"
        g["city"] = city
        g["source"] = g["source"].fillna("imputed_row") if "source" in g else "unknown"

        for col in RAW_COLS:
            if col not in g:
                g[col] = np.nan

        # 2. physical bounds
        for col, (lo, hi) in BOUNDS.items():
            bad = g[col].notna() & ((g[col] < lo) | (g[col] > hi))
            if bad.any():
                g.loc[bad, col] = np.nan
                dq.record("impute", f"value outside physical range [{lo}, {hi}]",
                          "set to NaN, then imputed", city=city, column=col, count=int(bad.sum()))

        n_imputed = pd.Series(0, index=g.index)

        def apply(col, filled, method):
            nonlocal n_imputed
            for m, cnt in method[method != ""].value_counts().items():
                dq.record("impute", "missing values", m, city=city, column=col, count=int(cnt))
            n_imputed = n_imputed + (method != "").astype(int)
            return filled

        # 3. gap filling
        for col in CONTINUOUS + PERSISTENCE:
            if g[col].isna().all():
                dq.record("impute", "column entirely missing", "left as NaN",
                          city=city, column=col, count=len(g))
                continue
            kind = "persistence" if col in PERSISTENCE else "continuous"
            filled, method = _impute_series(g[col], kind)
            g[col] = apply(col, filled, method)

        # wind direction (circular): impute on sin/cos, then recombine
        rad = np.deg2rad(g["wind_direction_deg"])
        if rad.notna().any():
            orig_na = g["wind_direction_deg"].isna()
            sin_f, m_s = _impute_series(np.sin(rad), "continuous")
            cos_f, m_c = _impute_series(np.cos(rad), "continuous")
            method = m_s.where(m_s != "", m_c)
            recombined = np.rad2deg(np.arctan2(sin_f, cos_f)) % 360
            fill = orig_na & sin_f.notna() & cos_f.notna()
            g.loc[fill, "wind_direction_deg"] = recombined[fill]
            apply("wind_direction_deg", g["wind_direction_deg"], method)

        # remaining gaps
        for col in RAW_COLS:
            left = int(g[col].isna().sum())
            if left and not g[col].isna().all():
                dq.record("impute", f"gap longer than {MAX_GAP}h or no history",
                          "left as NaN (excluded from training)", city=city, column=col, count=left)

        g["n_imputed"] = n_imputed
        g["is_imputed"] = g["n_imputed"] > 0
        frames.append(g.reset_index())

    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(KEY).reset_index(drop=True)
