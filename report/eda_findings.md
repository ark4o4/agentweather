# EDA findings (auto-generated from the data)

**Coverage:** 26,280 hourly rows, 3 cities (Miami, Orlando, Tampa), 2025-12-29 to 2026-12-28 (UTC). Imputed rows: 5.

## Temperature, humidity, wind (mean ± std)

| City | Temperature (°C) | Humidity (%) | Wind (km/h) | Dominant wind from |
|---|---|---|---|---|
| Miami | 24.5 ± 4.9 | 78 ± 11 | 11.2 ± 5.7 | E |
| Orlando | 22.7 ± 6.9 | 71 ± 19 | 9.5 ± 5.6 | NE |
| Tampa | 23.3 ± 6.6 | 75 ± 17 | 8.9 ± 5.3 | NE |

## Daily and seasonal rhythm

- **Miami:** temperature peaks around 14:00 local, UV around 13:00; warmest month 7, coolest month 2, wettest month 11 (month numbers).
- **Orlando:** temperature peaks around 14:00 local, UV around 13:00; warmest month 7, coolest month 1, wettest month 11 (month numbers).
- **Tampa:** temperature peaks around 15:00 local, UV around 13:00; warmest month 6, coolest month 1, wettest month 8 (month numbers).

## Rain

| City | Hours with measurable rain (>0.1 mm) | Mean rain probability (%) | Max hourly rain (mm) |
|---|---|---|---|
| Miami | 3.6% | 7.5 | 96.5 |
| Orlando | 3.6% | 7.4 | 81.0 |
| Tampa | 2.9% | 6.7 | 97.9 |

Precipitation is zero-inflated and heavy-tailed, so errors on it will be dominated by rare events. RMSE alone understates that, which is why MAE and the rain-probability output are reported separately.

## Air quality (share of hours per US AQI category, %)

| City | Good | Moderate | Unhealthy (sensitive) | Unhealthy | Very unhealthy | Hazardous |
|---|---|---|---|---|---|---|
| Miami | 75.0 | 24.8 | 0.1 | 0.0 | 0.0 | 0.0 |
| Orlando | 72.3 | 27.7 | 0.0 | 0.0 | 0.0 | 0.0 |
| Tampa | 64.6 | 35.3 | 0.1 | 0.0 | 0.0 | 0.0 |

UV index is 8 or higher in 3.4% of all hours.

## Strongest relationships (|r|, all cities)

- temperature_c vs heat_index_c: r = +0.97
- aqi vs pm2_5: r = +0.56
- humidity_pct vs ozone: r = -0.55
- uv_index vs heat_index_c: r = +0.55
- temperature_c vs uv_index: r = +0.50
- humidity_pct vs uv_index: r = -0.45

## How hard is a 24-hour forecast? (naive baseline)

The naive baseline predicts that conditions 24 h from now equal conditions now. Every trained model must beat these numbers.

| Metric | Autocorrelation at 24 h | Naive RMSE | Naive MAE | Naive R² |
|---|---|---|---|---|
| temperature_c | 0.88 | 3.06 | 2.02 | 0.75 |
| humidity_pct | 0.65 | 12.69 | 9.03 | 0.30 |
| precipitation_mm | 0.01 | 3.81 | 0.42 | -0.99 |
| rain_probability | 0.36 | 15.82 | 7.82 | -0.27 |
| aqi | 0.57 | 9.99 | 7.42 | 0.13 |
| uv_index | 0.93 | 0.92 | 0.33 | 0.87 |
| wind_speed_kmh | 0.51 | 5.49 | 4.12 | 0.02 |
| wind_dir_sin | nan | 0.72 | 0.51 | -0.10 |
| wind_dir_cos | nan | 0.76 | 0.55 | -0.23 |

A high 24 h autocorrelation means the daily cycle already explains much of the signal (hard baseline). A low one (typically rain and wind) means there is more room for models to improve.
