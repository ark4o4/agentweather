"""Fuse all sources into ONE record per (city, timestamp).

Strategy (documented in docs/imputation_strategy.md):
  * Open-Meteo weather + Open-Meteo air quality are the primary sources.
  * OpenWeather fills weather gaps only where Open-Meteo has nothing (fallback).
  * AQICN is kept as a SEPARATE cross-check feature (aqicn_aqi, aqi_diff). It is
    only used to fill AQI when the primary AQI is missing.
"""
import numpy as np
import pandas as pd

from features.quality import DataQualityLog
from features.schema import AQ_COLS, CROSSCHECK_COLS, KEY, WEATHER_COLS, to_utc_ns


def _clean(df, cols: list[str], label: str, dq: DataQualityLog) -> pd.DataFrame:
    if df is None or len(df) == 0:
        out = pd.DataFrame({"city": pd.Series(dtype="object"),
                            "timestamp": pd.Series(dtype="datetime64[ns, UTC]")})
        for c in cols:
            out[c] = pd.Series(dtype="object" if c in ("source", "aqicn_station") else "float64")
        return out
    out = df.copy()
    out["timestamp"] = to_utc_ns(out["timestamp"])
    for c in cols:
        if c not in out.columns:
            out[c] = np.nan
    dupes = int(out.duplicated(KEY).sum())
    if dupes:
        dq.record("fuse", f"{dupes} duplicate (city, timestamp) rows in {label}",
                  "kept the latest row", count=dupes)
        out = out.drop_duplicates(KEY, keep="last")
    return out[KEY + cols]


def fuse_sources(weather, aq, aqicn=None, weather_fallback=None,
                 dq: DataQualityLog | None = None) -> pd.DataFrame:
    dq = dq if dq is not None else DataQualityLog()
    w = _clean(weather, ["source"] + WEATHER_COLS, "weather", dq)
    a = _clean(aq, AQ_COLS, "air quality", dq)
    base = w.merge(a, on=KEY, how="outer")

    # --- weather fallback (OpenWeather): only fills what Open-Meteo lacks ---
    fb = _clean(weather_fallback, ["source"] + WEATHER_COLS, "weather fallback", dq)
    if len(fb):
        b = base.set_index(KEY)
        f = fb.set_index(KEY)
        new_rows = int(len(f.index.difference(b.index)))
        merged = b.combine_first(f)
        existing = b.index
        filled_cells = int((b.loc[existing, WEATHER_COLS].isna()
                            & merged.loc[existing, WEATHER_COLS].notna()).sum().sum())
        if new_rows or filled_cells:
            dq.record("fuse", "Open-Meteo weather missing", "filled from OpenWeather fallback",
                      count=new_rows + filled_cells,
                      detail=f"{new_rows} new rows, {filled_cells} cells")
        base = merged.reset_index()
    base["source"] = base["source"].fillna("missing_weather")

    # --- AQICN cross-check ---
    ac = _clean(aqicn, ["aqicn_aqi", "aqicn_station"], "AQICN", dq)
    base = base.merge(ac, on=KEY, how="left") if len(ac) else base.assign(
        aqicn_aqi=np.nan, aqicn_station=None)
    base["aqi_diff"] = base["aqicn_aqi"] - base["aqi"]

    mask = base["aqi"].isna() & base["aqicn_aqi"].notna()
    if mask.any():
        base.loc[mask, "aqi"] = base.loc[mask, "aqicn_aqi"]
        dq.record("fuse", "Open-Meteo AQI missing", "filled from AQICN station reading",
                  column="aqi", count=int(mask.sum()))

    cols = KEY + ["source"] + WEATHER_COLS + AQ_COLS + CROSSCHECK_COLS
    return base[cols].sort_values(KEY).reset_index(drop=True)
