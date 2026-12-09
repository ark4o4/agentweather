# AgentWeather

Automated 24-hour forecasts of weather and air quality for **Miami, Florida**,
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

## Status
Work in progress. See commit history.
