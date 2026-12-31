# Model comparison (validation set, pooled over all cities)

RMSE per target. **Bold** = best model for that target. 'vs base' is the RMSE change relative to the naive baseline (negative = better than the baseline).

| Target | Baseline | ridge | rf | sarimax | lstm |
|---|---|---|---|---|---|
| aqi | 9.576 | **7.164 (-25%)** | 8.440 (-12%) | 8.961 (-6%) | 7.582 (-21%) |
| temperature_c | 4.318 | 3.701 (-14%) | 3.922 (-9%) | 4.405 (+2%) | **3.660 (-15%)** |
| precipitation_mm | 2.602 | 1.845 (-29%) | 1.856 (-29%) | 1.844 (-29%) | **1.834 (-30%)** |
| rain_probability | 26.551 | 20.972 (-21%) | 20.929 (-21%) | **20.492 (-23%)** | 21.012 (-21%) |
| humidity_pct | 14.370 | 13.251 (-8%) | 13.199 (-8%) | **12.508 (-13%)** | 13.502 (-6%) |
| uv_index | 0.898 | 0.845 (-6%) | **0.779 (-13%)** | 0.909 (+1%) | 1.019 (+14%) |
| wind_speed_kmh | 6.428 | 5.144 (-20%) | 5.311 (-17%) | 5.336 (-17%) | **5.130 (-20%)** |
| wind_dir_sin | 0.786 | **0.636 (-19%)** | 0.683 (-13%) | 0.661 (-16%) | 0.665 (-15%) |
| wind_dir_cos | 0.825 | 0.677 (-18%) | 0.685 (-17%) | 0.674 (-18%) | **0.608 (-26%)** |

## Overall score (mean RMSE ratio vs baseline; below 1.00 beats the baseline)

- **ridge**: 0.822
- **rf**: 0.845
- **sarimax**: 0.868
- **lstm**: 0.844

## Registry decisions

| Model | Candidate score | Incumbent score | Decision |
|---|---|---|---|
| agentweather_ridge | 0.8221 | 0.8171 | kept incumbent v1 |
| agentweather_rf | 0.8449 | 0.8348 | kept incumbent v2 |
| agentweather_sarimax | 0.8676 | 0.867 | kept incumbent v3 |
| agentweather_lstm | 0.8436 | 0.8505 | promoted to v4 |

## Champions (best family per target)

- aqi: **ridge**
- temperature_c: **lstm**
- precipitation_mm: **lstm**
- rain_probability: **sarimax**
- humidity_pct: **sarimax**
- uv_index: **rf**
- wind_speed_kmh: **lstm**
- wind_dir_sin: **ridge**
- wind_dir_cos: **lstm**

## Where a model did NOT beat the naive baseline (reported honestly)

- sarimax on temperature_c: RMSE 4.405 vs baseline 4.318
- sarimax on uv_index: RMSE 0.909 vs baseline 0.898
- lstm on uv_index: RMSE 1.019 vs baseline 0.898
