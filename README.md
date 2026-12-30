# AgentWeather

Automated 24-hour forecasts of weather and air quality for **Miami, Orlando and Tampa, Florida**,
powered by a feature/training pipeline and a team of LangGraph agents.

**[Live dashboard](https://agentweather-404.streamlit.app/)** · **[Final report (PDF)](report/final_report.pdf)**

## Metrics predicted
AQI, temperature (°C), precipitation (mm and rain probability), humidity (%), UV index, wind (speed and direction).

## Architecture
```
Open-Meteo / AQICN / OpenWeather
        ↓ hourly (GitHub Actions)
Feature pipeline → Hopsworks Feature Store
        ↓ daily + on drift
Training pipeline → Model Registry (SARIMAX, Ridge, Random Forest, LSTM)
        ↓
LangGraph agents: Forecast → Alert → Drift → Weather Report
        ↓
Streamlit dashboard
```

## Repo layout
- `features/` – fetch, fuse, impute, engineer, backfill
- `training/` – models, evaluation, registry, SHAP and LIME
- `agents/` – LangGraph graph and the four agents
- `app/` – Streamlit dashboard
- `notebooks/` – EDA
- `report/` – final report, model comparison, EDA and explanations
- `state/` – forecasts, alerts, reports and agent logs, saved by the hourly job
- `tests/` – run with `python -m pytest -q`

## Setup
```bash
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # add your keys
```

## Run it
```bash
python -m features.backfill --days 365 --out data/backfill.csv                  # one year of history
python -m training.train --csv data/backfill.csv --registry hopsworks           # train and register
python -m features.run_hourly --registry hopsworks                              # features, then the four agents
```
GitHub Actions does this on a schedule: `hourly.yml` runs the features and agents, `train.yml` trains daily and when
the Drift Agent asks for it. GitHub can delay or skip scheduled runs, so the hourly job
tries four times an hour, skips an hour that is already done, and fills in the hours that were missed.

## Dashboard
```bash
streamlit run app/streamlit_app.py
```
It reads only `state/` and `report/`, so it needs no API keys. `app/requirements.txt` is what
Streamlit Community Cloud installs.

## Drift detection
A few days of weather never look like a whole year, so a fixed PSI limit raises false alarms. Training scores
every 3.5-day window of its own history and uses the 99th percentile as each feature's limit.

When drift is found, the agent asks for an extra training run and alerts the team with a GitHub issue.

## Alert quality
After each training run the alert rules are replayed on the validation period, on the forecasts and on what really
happened. The hits, misses and false alarms are in `report/alert_quality.csv` and on the dashboard.

## Explainability
`python -m training.explain --csv data/backfill.csv --registry hopsworks` writes SHAP and LIME results to `report/`.
Daily training refreshes them.

## Results
All four model families beat the naive baseline ("same as 24 hours ago") on average. Ridge is best overall, and the
best registered model is used for each metric. The current numbers are in
[report/model_comparison.md](report/model_comparison.md).
