# Model comparison (validation set, pooled over all cities)

RMSE per target. **Bold** = best model for that target. 'vs base' is the RMSE change relative to the naive baseline (negative = better than the baseline).

| Target | Baseline | ridge | rf | sarimax | lstm |
|---|---|---|---|---|---|
| aqi | 9.644 | **7.195 (-25%)** | 8.459 (-12%) | 9.068 (-6%) | 7.653 (-21%) |
| temperature_c | 4.313 | 3.697 (-14%) | 3.864 (-10%) | 4.301 (-0%) | **3.650 (-15%)** |
| precipitation_mm | 2.602 | 1.845 (-29%) | 1.858 (-29%) | 1.844 (-29%) | **1.841 (-29%)** |
| rain_probability | 26.534 | 20.924 (-21%) | 20.838 (-21%) | **20.519 (-23%)** | 21.010 (-21%) |
| humidity_pct | 14.201 | 13.135 (-8%) | 13.208 (-7%) | **12.548 (-12%)** | 12.793 (-10%) |
| uv_index | 0.908 | 0.846 (-7%) | **0.781 (-14%)** | 0.923 (+2%) | 1.035 (+14%) |
| wind_speed_kmh | 6.395 | **5.036 (-21%)** | 5.227 (-18%) | 5.280 (-17%) | 5.111 (-20%) |
| wind_dir_sin | 0.785 | **0.632 (-19%)** | 0.670 (-15%) | 0.659 (-16%) | 0.647 (-18%) |
| wind_dir_cos | 0.824 | 0.679 (-18%) | 0.684 (-17%) | 0.679 (-18%) | **0.613 (-26%)** |

## Overall score (mean RMSE ratio vs baseline; below 1.00 beats the baseline)

- **ridge**: 0.819
- **rf**: 0.840
- **sarimax**: 0.868
- **lstm**: 0.838

## Registry decisions

| Model | Candidate score | Incumbent score | Decision |
|---|---|---|---|
| agentweather_ridge | 0.8193 | 0.8147 | kept incumbent v1 |
| agentweather_rf | 0.8404 | 0.8317 | kept incumbent v2 |
| agentweather_sarimax | 0.8675 | 0.8694 | promoted to v4 |
| agentweather_lstm | 0.8384 | 0.8392 | promoted to v5 |

## Champions (best family per target)

- aqi: **ridge**
- temperature_c: **lstm**
- precipitation_mm: **lstm**
- rain_probability: **rf**
- humidity_pct: **sarimax**
- uv_index: **rf**
- wind_speed_kmh: **ridge**
- wind_dir_sin: **ridge**
- wind_dir_cos: **lstm**

## Where a model did NOT beat the naive baseline (reported honestly)

- sarimax on uv_index: RMSE 0.923 vs baseline 0.908
- lstm on uv_index: RMSE 1.035 vs baseline 0.908
