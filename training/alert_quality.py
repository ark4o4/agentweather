"""How good are the alerts? Replay the Alert Agent's rules on the validation period, which no model was trained on.

For every city and day the rules run twice: on the forecasts made 24 hours earlier and on what really happened.
  hit = alert and hazard, miss = hazard without alert, false alarm = alert without hazard."""
import copy
import logging
from pathlib import Path

import pandas as pd

from agents.curve import make_rain_consistent
from agents.rules import SIMPLE_RULES, evaluate_city
from features.engineer import heat_index_c
from features.schema import TARGET_BASE
from training.data import targets_of

logger = logging.getLogger(__name__)
HAZARDS = [*SIMPLE_RULES, "fire_weather"]
LOCAL_TZ = "America/New_York"
MIN_HOURS = 20          # days with fewer forecast hours (the two ends of the period) are left out


def _hazards(values: pd.DataFrame, when: pd.Series) -> set[str]:
    curve = values.set_axis(pd.DatetimeIndex(when))
    curve["heat_index_c"] = heat_index_c(curve["temperature_c"], curve["humidity_pct"])
    return {f.hazard for f in evaluate_city(curve)}


def alert_quality(rows: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """`rows` are hourly forecast origins with their 24h-ahead truth, `preds` the forecasts for the same rows."""
    when = rows["timestamp"] + pd.Timedelta(hours=24)
    forecast = make_rain_consistent(preds[TARGET_BASE].astype(float).copy())
    truth = targets_of(rows).astype(float)
    truth["rain_probability"] = 100.0       # it did rain that much, so the forecast-only 70% condition does not apply
    count = {h: {"hits": 0, "misses": 0, "false_alarms": 0, "quiet_days": 0} for h in HAZARDS}
    for _, idx in rows.groupby([rows["city"], when.dt.tz_convert(LOCAL_TZ).dt.date]).groups.items():
        if len(idx) < MIN_HOURS:
            continue
        said, was = _hazards(forecast.loc[idx], when.loc[idx]), _hazards(truth.loc[idx], when.loc[idx])
        for h in HAZARDS:
            key = {(True, True): "hits", (False, True): "misses", (True, False): "false_alarms"}.get(
                (h in said, h in was), "quiet_days")
            count[h][key] += 1
    out = pd.DataFrame(count).T.rename_axis("hazard").reset_index()
    total = {"hazard": "all", **out.drop(columns="hazard").sum().to_dict()}
    out = pd.concat([out, pd.DataFrame([total])], ignore_index=True)
    out["precision"] = out["hits"] / (out["hits"] + out["false_alarms"]).where(lambda n: n > 0)
    out["recall"] = out["hits"] / (out["hits"] + out["misses"]).where(lambda n: n > 0)
    out["first_day"], out["last_day"] = str(when.min().date()), str(when.max().date())
    return out


def write_alert_quality(models: dict, champions: dict, history: pd.DataFrame, val: pd.DataFrame,
                        report_dir: str | Path) -> pd.DataFrame:
    rows = val.reset_index(drop=True)
    preds = pd.DataFrame(index=rows.index, columns=TARGET_BASE, dtype="float64")
    for fam in sorted(set(champions.values())):
        targets, model = [t for t, f in champions.items() if f == fam], models[fam]
        if fam == "sarimax":                     # slow per forecast, so skip the targets it is not used for
            model = copy.copy(model)
            model.params = {k: v for k, v in model.params.items() if k[1] in targets}
        preds[targets] = model.predict(history, rows)[targets]
    out = alert_quality(rows, preds)
    out.to_csv(Path(report_dir) / "alert_quality.csv", index=False)
    return out
