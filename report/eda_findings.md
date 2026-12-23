# EDA findings (auto-generated from the data)

**Coverage:** 26,280 hourly rows, 3 cities (Miami, Orlando, Tampa), 2025-12-22 to 2026-12-21 (UTC). Imputed rows: 0.

## Temperature, humidity, wind (mean ± std)

| City | Temperature (°C) | Humidity (%) | Wind (km/h) | Dominant wind from |
|---|---|---|---|---|
| Miami | 24.5 ± 4.9 | 78 ± 11 | 11.1 ± 5.7 | E |
| Orlando | 22.8 ± 6.8 | 71 ± 19 | 9.4 ± 5.5 | NE |
| Tampa | 23.3 ± 6.5 | 75 ± 17 | 8.8 ± 5.3 | NE |

## Daily and seasonal rhythm

- **Miami:** temperature peaks around 14:00 local, UV around 13:00; warmest month 7, coolest month 2, wettest month 11 (month numbers).
- **Orlando:** temperature peaks around 14:00 local, UV around 13:00; warmest month 7, coolest month 1, wettest month 11 (month numbers).
- **Tampa:** temperature peaks around 15:00 local, UV around 13:00; warmest month 6, coolest month 1, wettest month 9 (month numbers).

## Rain

| City | Hours with measurable rain (>0.1 mm) | Mean rain probability (%) | Max hourly rain (mm) |
|---|---|---|---|
| Miami | 3.6% | 7.4 | 108.7 |
| Orlando | 3.5% | 7.3 | 193.7 |
| Tampa | 2.8% | 6.5 | 147.2 |

Precipitation is zero-inflated and heavy-tailed, so errors on it will be dominated by rare events. RMSE alone understates that, which is why MAE and the rain-probability output are reported separately.

## Air quality (share of hours per US AQI category, %)

| City | Good | Moderate | Unhealthy (sensitive) | Unhealthy | Very unhealthy | Hazardous |
|---|---|---|---|---|---|---|
| Miami | 75.1 | 24.8 | 0.1 | 0.0 | 0.0 | 0.0 |
| Orlando | 71.8 | 28.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| Tampa | 63.9 | 36.0 | 0.1 | 0.0 | 0.0 | 0.0 |

UV index is 8 or higher in 3.4% of all hours.

## Strongest relationships (|r|, all cities)

- temperature_c vs heat_index_c: r = +0.97
- humidity_pct vs ozone: r = -0.56
- aqi vs pm2_5: r = +0.56
- uv_index vs heat_index_c: r = +0.56
- temperature_c vs uv_index: r = +0.50
- humidity_pct vs uv_index: r = -0.45

## How hard is a 24-hour forecast? (naive baseline)

The naive baseline predicts that conditions 24 h from now equal conditions now. Every trained model must beat these numbers.

| Metric | Autocorrelation at 24 h | Naive RMSE | Naive MAE | Naive R² |
|---|---|---|---|---|
| temperature_c | 0.89 | 2.90 | 1.93 | 0.77 |
| humidity_pct | 0.66 | 12.56 | 8.94 | 0.31 |
| precipitation_mm | 0.00 | 4.85 | 0.46 | -1.00 |
| rain_probability | 0.38 | 15.54 | 7.60 | -0.25 |
| aqi | 0.57 | 9.98 | 7.41 | 0.14 |
| uv_index | 0.93 | 0.92 | 0.33 | 0.87 |
| wind_speed_kmh | 0.51 | 5.46 | 4.09 | 0.02 |
| wind_dir_sin | nan | 0.72 | 0.51 | -0.09 |
| wind_dir_cos | nan | 0.75 | 0.54 | -0.22 |

A high 24 h autocorrelation means the daily cycle already explains much of the signal (hard baseline). A low one (typically rain and wind) means there is more room for models to improve.
