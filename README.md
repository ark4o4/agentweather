# AgentWeather

Automated 24-hour forecasts of weather and air quality for **Miami, Orlando and Tampa, Florida**,
powered by a feature/training pipeline and a team of LangGraph agents.

## Metrics predicted
AQI, temperature (°C), precipitation (mm and rain probability), humidity (%), UV index, wind (speed and direction).

## Architecture
```
Open-Meteo / AQICN / OpenWeather
        ↓ hourly (GitHub Actions)
Feature pipeline → Hopsworks Feature Store
        ↓ daily + on drift
Training pipeline → Model Registry (SARIMAX/Prophet, Ridge/RF, LSTM)
        ↓
LangGraph agents: Forecast → Alert → Drift → Weather Report
        ↓
Streamlit dashboard
```

## Repo layout
- `features/` – fetch, fuse, impute, engineer, backfill
- `training/` – models, evaluation, registry
- `agents/` – LangGraph graph and the four agents
- `app/` – Streamlit dashboard
- `notebooks/` – EDA
- `report/` – final project report

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your keys
```

## Dashboard
```bash
streamlit run app/streamlit_app.py
```
It reads only `state/` and `report/`, so it needs no API keys. `app/requirements.txt` is what
Streamlit Community Cloud installs.

## Drift detection
A few days of weather never look like a whole year, so a fixed PSI limit raises false alarms. Training scores
every 3.5-day window of its own history and uses the 99th percentile as each feature's limit.

## Explainability
`python -m training.explain --csv data/backfill.csv --registry hopsworks` writes SHAP and LIME results to `report/`.
Daily training refreshes them.

## Status
Work in progress. See commit history.
