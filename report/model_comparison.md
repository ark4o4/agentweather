# Model comparison (validation set, pooled over all cities)

RMSE per target. **Bold** = best model for that target. 'vs base' is the RMSE change relative to the naive baseline (negative = better than the baseline).

| Target | Baseline | ridge | rf | sarimax | lstm |
|---|---|---|---|---|---|
| aqi | 9.569 | **7.017 (-27%)** | 8.723 (-9%) | 9.012 (-6%) | 7.831 (-18%) |
| temperature_c | 4.387 | **3.704 (-16%)** | 3.934 (-10%) | 4.327 (-1%) | 3.721 (-15%) |
| precipitation_mm | 2.588 | 1.835 (-29%) | 1.843 (-29%) | 1.834 (-29%) | **1.825 (-29%)** |
| rain_probability | 26.356 | 20.802 (-21%) | 20.649 (-22%) | **20.353 (-23%)** | 21.007 (-20%) |
| humidity_pct | 14.534 | 13.179 (-9%) | 13.089 (-10%) | **12.894 (-11%)** | 13.395 (-8%) |
| uv_index | 0.882 | 0.824 (-7%) | **0.763 (-14%)** | 0.900 (+2%) | 1.084 (+23%) |
| wind_speed_kmh | 6.378 | **5.132 (-20%)** | 5.284 (-17%) | 5.264 (-17%) | 5.245 (-18%) |
| wind_dir_sin | 0.786 | **0.635 (-19%)** | 0.690 (-12%) | 0.668 (-15%) | 0.654 (-17%) |
| wind_dir_cos | 0.820 | 0.668 (-19%) | 0.668 (-19%) | 0.667 (-19%) | **0.619 (-25%)** |

## Overall score (mean RMSE ratio vs baseline; below 1.00 beats the baseline)

- **ridge**: 0.816
- **rf**: 0.843
- **sarimax**: 0.867
- **lstm**: 0.859

## Registry decisions

| Model | Candidate score | Incumbent score | Decision |
|---|---|---|---|
| agentweather_ridge | 0.8159 | 0.8147 | kept incumbent v1 |
| agentweather_rf | 0.8432 | 0.8349 | kept incumbent v2 |
| agentweather_sarimax | 0.8672 | 0.8674 | promoted to v3 |
| agentweather_lstm | 0.8587 | 0.8561 | kept incumbent v2 |

## Champions (best family per target)

- aqi: **ridge**
- temperature_c: **ridge**
- precipitation_mm: **lstm**
- rain_probability: **rf**
- humidity_pct: **sarimax**
- uv_index: **rf**
- wind_speed_kmh: **ridge**
- wind_dir_sin: **lstm**
- wind_dir_cos: **lstm**

## Where a model did NOT beat the naive baseline (reported honestly)

- sarimax on uv_index: RMSE 0.900 vs baseline 0.882
- lstm on uv_index: RMSE 1.084 vs baseline 0.882
