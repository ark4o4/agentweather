# Data fusion, validation and imputation strategy

This document is the source for the "data sources, imputation and issues" part of the report.

## Sources and priority
| Source | Role | Notes |
|---|---|---|
| Open-Meteo weather | Primary (live and history) | temperature, humidity, precipitation, rain probability, wind, UV |
| Open-Meteo air quality | Primary AQI | US AQI plus PM2.5, PM10, ozone, NO2, dust |
| AQICN | Cross-check | Nearest station by coordinates. Stored as `aqicn_aqi`, `aqicn_station`, `aqi_diff`. Fills AQI only if the primary value is missing |
| OpenWeather | Weather fallback | One current observation. Used only when Open-Meteo fails. UV and rain probability stay missing |

All timestamps are UTC, hourly. After fusion there is exactly one record per `(city, timestamp)`.
Duplicates are dropped (latest kept) and logged.

## Validation
Values outside physical bounds (for example humidity above 100 %, negative precipitation)
are set to NaN and logged, then handled by imputation.

**Real issue found in the data:** the one-year Open-Meteo history contains hourly rainfall values of up to
194 mm (for example Orlando, 15 March, in the dry season). Five hours exceed 100 mm, which is not credible for a
single hour and looks like a model artifact in the reanalysis feed. The bound for precipitation is therefore
100 mm/h: such values are removed, logged to the data-quality log and imputed (forward-fill). The unmodified
values remain in the `raw_observations` feature group.

## Imputation cascade (per city, per column)
| Gap length | Method | Why |
|---|---|---|
| Missing timestamps | Reindex to a complete hourly grid | Missing hours become visible gaps instead of silent skips |
| 1-3 h | Linear interpolation (continuous variables) | Weather changes smoothly over a few hours |
| 1-3 h | Forward-fill (precipitation, rain probability) | Intermittent variables must not be smoothed into drizzle |
| 1-3 h | Interpolate sin/cos, then recombine (wind direction) | 350 degrees to 10 degrees must pass through north, not south |
| 4-24 h | Same hour the previous day | Diurnal cycles dominate temperature, UV and AQI |
| > 24 h | Left as NaN, logged | Inventing a day of data would corrupt training; such rows are excluded |

Every filled row is flagged (`n_imputed`, `is_imputed`) so models and the report can quantify it.
Every event is written to the data-quality log (stage, city, column, issue, action, count).

## Targets and leakage control
`target_X` at time t is the value of X at t + 24 h, matched by timestamp (not row position).
The newest 24 hours have no target; they are used only for forecasting.
The naive baseline for a target at time t is the value 24 h before the target time, which is the
current observation at time t. Wind direction is predicted as sin/cos components.

## Derived features
Cyclical hour and month, day of week, heat index ("feels like"), wind direction sin/cos,
rolling means (3/6/24 h), rolling precipitation sums, and 1 h / 3 h rates of change.

## Known limitations (for the report)
* AQICN returns only the latest reading, so the cross-check history grows from the first hourly run.
* Open-Meteo values for past hours are model analyses, not station measurements.
* Gaps over 24 h are not imputed by design.
