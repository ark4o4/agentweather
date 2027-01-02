# Model comparison (validation set, pooled over all cities)

RMSE per target. **Bold** = best model for that target. 'vs base' is the RMSE change relative to the naive baseline (negative = better than the baseline).

| Target | Baseline | ridge | rf | sarimax | lstm |
|---|---|---|---|---|---|
| aqi | 9.702 | **7.226 (-26%)** | 8.514 (-12%) | 9.160 (-6%) | 7.347 (-24%) |
| temperature_c | 4.294 | 3.672 (-14%) | 3.832 (-11%) | 4.355 (+1%) | **3.601 (-16%)** |
| precipitation_mm | 2.602 | 1.844 (-29%) | 1.856 (-29%) | 1.843 (-29%) | **1.839 (-29%)** |
| rain_probability | 25.665 | 19.776 (-23%) | 19.585 (-24%) | **19.472 (-24%)** | 19.521 (-24%) |
| humidity_pct | 14.087 | 12.834 (-9%) | 12.933 (-8%) | 12.570 (-11%) | **12.485 (-11%)** |
| uv_index | 0.893 | 0.825 (-8%) | **0.746 (-16%)** | 0.915 (+3%) | 0.926 (+4%) |
| wind_speed_kmh | 6.317 | **4.883 (-23%)** | 5.005 (-21%) | 5.151 (-18%) | 4.894 (-23%) |
| wind_dir_sin | 0.786 | **0.632 (-20%)** | 0.676 (-14%) | 0.659 (-16%) | 0.660 (-16%) |
| wind_dir_cos | 0.822 | 0.681 (-17%) | 0.683 (-17%) | 0.682 (-17%) | **0.616 (-25%)** |

## Overall score (mean RMSE ratio vs baseline; below 1.00 beats the baseline)

- **ridge**: 0.814
- **rf**: 0.832
- **sarimax**: 0.870
- **lstm**: 0.817

## Registry decisions

| Model | Candidate score | Incumbent score | Decision |
|---|---|---|---|
| agentweather_ridge | 0.8135 | 0.8103 | kept incumbent v1 |
| agentweather_rf | 0.8316 | 0.8257 | kept incumbent v2 |
| agentweather_sarimax | 0.8697 | 0.8686 | kept incumbent v4 |
| agentweather_lstm | 0.8168 | 0.8322 | promoted to v6 |

## Champions (best family per target)

- aqi: **ridge**
- temperature_c: **lstm**
- precipitation_mm: **lstm**
- rain_probability: **rf**
- humidity_pct: **lstm**
- uv_index: **rf**
- wind_speed_kmh: **lstm**
- wind_dir_sin: **ridge**
- wind_dir_cos: **lstm**

## Where a model did NOT beat the naive baseline (reported honestly)

- sarimax on temperature_c: RMSE 4.355 vs baseline 4.294
- sarimax on uv_index: RMSE 0.915 vs baseline 0.893
- lstm on uv_index: RMSE 0.926 vs baseline 0.893
