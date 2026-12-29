# Model comparison (validation set, pooled over all cities)

RMSE per target. **Bold** = best model for that target. 'vs base' is the RMSE change relative to the naive baseline (negative = better than the baseline).

| Target | Baseline | ridge | rf | sarimax | lstm |
|---|---|---|---|---|---|
| aqi | 9.569 | **7.191 (-25%)** | 8.431 (-12%) | 9.012 (-6%) | 8.173 (-15%) |
| temperature_c | 4.387 | **3.702 (-16%)** | 3.929 (-10%) | 4.351 (-1%) | 3.973 (-9%) |
| precipitation_mm | 2.588 | 1.835 (-29%) | 1.855 (-28%) | 1.834 (-29%) | **1.833 (-29%)** |
| rain_probability | 26.356 | 20.661 (-22%) | **20.320 (-23%)** | 20.353 (-23%) | 20.768 (-21%) |
| humidity_pct | 14.534 | 13.482 (-7%) | 13.078 (-10%) | **12.928 (-11%)** | 13.638 (-6%) |
| uv_index | 0.882 | 0.829 (-6%) | **0.757 (-14%)** | 0.900 (+2%) | 0.974 (+10%) |
| wind_speed_kmh | 6.378 | **5.116 (-20%)** | 5.167 (-19%) | 5.264 (-17%) | 5.465 (-14%) |
| wind_dir_sin | 0.786 | **0.634 (-19%)** | 0.685 (-13%) | 0.668 (-15%) | 0.634 (-19%) |
| wind_dir_cos | 0.820 | 0.684 (-17%) | 0.664 (-19%) | 0.667 (-19%) | **0.610 (-26%)** |

## Overall score (mean RMSE ratio vs baseline; below 1.00 beats the baseline)

- **ridge**: 0.822
- **rf**: 0.835
- **sarimax**: 0.868
- **lstm**: 0.856

## Registry decisions

| Model | Candidate score | Incumbent score | Decision |
|---|---|---|---|
| agentweather_ridge | 0.8221 | 0.8147 | kept incumbent v1 |
| agentweather_rf | 0.8349 | 0.8407 | promoted to v2 |
| agentweather_sarimax | 0.8681 | 0.8681 | kept incumbent v1 |
| agentweather_lstm | 0.8561 | 0.8594 | promoted to v2 |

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
- lstm on uv_index: RMSE 0.974 vs baseline 0.882
