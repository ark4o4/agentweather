# Model comparison (validation set, pooled over all cities)

RMSE per target. **Bold** = best model for that target. 'vs base' is the RMSE change relative to the naive baseline (negative = better than the baseline).

| Target | Baseline | ridge | rf | sarimax | lstm |
|---|---|---|---|---|---|
| aqi | 9.321 | **6.980 (-25%)** | 8.551 (-8%) | 8.804 (-6%) | 8.077 (-13%) |
| temperature_c | 4.337 | 3.658 (-16%) | 3.858 (-11%) | 4.308 (-1%) | **3.586 (-17%)** |
| precipitation_mm | 2.602 | 1.845 (-29%) | 1.858 (-29%) | **1.844 (-29%)** | 1.848 (-29%) |
| rain_probability | 26.498 | 20.918 (-21%) | 20.838 (-21%) | **20.435 (-23%)** | 20.775 (-22%) |
| humidity_pct | 14.229 | 12.990 (-9%) | 12.917 (-9%) | **12.361 (-13%)** | 13.624 (-4%) |
| uv_index | 0.896 | 0.838 (-6%) | **0.773 (-14%)** | 0.906 (+1%) | 1.001 (+12%) |
| wind_speed_kmh | 6.418 | **5.152 (-20%)** | 5.309 (-17%) | 5.316 (-17%) | 5.201 (-19%) |
| wind_dir_sin | 0.788 | **0.640 (-19%)** | 0.690 (-12%) | 0.667 (-15%) | 0.663 (-16%) |
| wind_dir_cos | 0.825 | 0.674 (-18%) | 0.680 (-18%) | 0.670 (-19%) | **0.607 (-26%)** |

## Overall score (mean RMSE ratio vs baseline; below 1.00 beats the baseline)

- **ridge**: 0.819
- **rf**: 0.845
- **sarimax**: 0.865
- **lstm**: 0.850

## Registry decisions

| Model | Candidate score | Incumbent score | Decision |
|---|---|---|---|
| agentweather_ridge | 0.8191 | 0.8156 | kept incumbent v1 |
| agentweather_rf | 0.845 | 0.8348 | kept incumbent v2 |
| agentweather_sarimax | 0.865 | 0.8649 | kept incumbent v3 |
| agentweather_lstm | 0.8499 | 0.8499 | kept incumbent v3 |

## Champions (best family per target)

- aqi: **ridge**
- temperature_c: **lstm**
- precipitation_mm: **sarimax**
- rain_probability: **rf**
- humidity_pct: **sarimax**
- uv_index: **rf**
- wind_speed_kmh: **ridge**
- wind_dir_sin: **ridge**
- wind_dir_cos: **lstm**

## Where a model did NOT beat the naive baseline (reported honestly)

- sarimax on uv_index: RMSE 0.906 vs baseline 0.896
- lstm on uv_index: RMSE 1.001 vs baseline 0.896
