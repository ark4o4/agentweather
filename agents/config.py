"""Thresholds for the agents. Every number that decides an action lives here, in one place."""
import os
from dataclasses import dataclass, field, fields

import yaml

from features.config import ROOT


@dataclass
class AgentConfig:
    # --- drift
    psi_alert: float = 0.25            # PSI above this = the feature's distribution has clearly shifted
    min_features_drifted: int = 3      # data drift = at least this many monitored features shifted
    data_window_hours: int = 168       # live window compared with the training reference
    model_window_hours: int = 72       # recent resolved forecasts used for the model-drift check
    model_error_ratio: float = 1.5     # error worse than 1.5x the validation error = degraded
    min_targets_degraded: int = 3      # model drift = at least this many targets degraded
    min_resolved_per_target: int = 24  # fewer resolved forecasts than this = not enough evidence
    retrain_cooldown_hours: int = 24   # at most one drift-triggered retraining per day
    # --- reports
    report_hour_utc: int = 11          # daily report is written at/after this UTC hour (about 6-7am in Florida)
    # --- LLM
    llm_models: list = field(default_factory=lambda: ["openai/gpt-oss-20b", "openai/gpt-oss-120b"])
    llm_timeout_s: float = 25.0
    llm_max_retries: int = 2
    llm_circuit_breaker: int = 3       # after this many consecutive failures stop calling the LLM for the run
    # --- state
    state_keep_days: int = 30
    mirror_every_hours: int = 6        # how often agent logs are mirrored to the Hopsworks Feature Store


def load_agent_config() -> AgentConfig:
    cfg = AgentConfig()
    try:
        raw = (yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8")) or {}).get("agents", {}) or {}
    except FileNotFoundError:
        raw = {}
    for f in fields(AgentConfig):
        if f.name in raw:
            setattr(cfg, f.name, raw[f.name])
    env_models = os.getenv("GROQ_MODELS") or os.getenv("GROQ_MODEL")
    if env_models:
        cfg.llm_models = [m.strip() for m in env_models.split(",") if m.strip()]
    return cfg
