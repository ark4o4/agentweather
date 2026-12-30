"""LLM access with the safety nets the project requires.

Order of defence for every call:
  1. retry transient errors with back-off          3. circuit breaker after repeated failures
  2. fall through an ordered list of models        4. a deterministic template as the last resort
Every call (prompt, response, latency, status) is logged; every failure goes to the failure log.
The pipeline therefore never stops because the LLM does."""
import logging
import os
import time
from dataclasses import dataclass
from typing import Callable

from agents.state_store import StateStore

logger = logging.getLogger(__name__)
PERMANENT_HINTS = ("decommission", "deprecated", "model_not_found", "does not exist", "not found", "invalid_api_key",
                   "401", "403")


@dataclass
class LLMResult:
    text: str
    used_llm: bool
    status: str
    model: str | None = None
    attempts: int = 0
    latency_ms: int = 0
    error: str | None = None


def make_groq_client(api_key: str, timeout: float = 25.0):
    from groq import Groq
    return Groq(api_key=api_key, timeout=timeout, max_retries=0)    # retries are handled here, with logging


def record_missed_failures(store: StateStore) -> int:
    """Failed calls that were retried successfully used to be in the call log only. Copy those into the failure log."""
    calls, fails = store.read("llm_calls"), store.read("failures")
    if calls.empty:
        return 0
    logged = set(fails.loc[fails["component"] == "llm", "run_id"].astype(str)) if len(fails) else set()
    runs = calls["run_id"].astype(str)
    missed = calls[(calls["status"] == "error") & ~runs.isin(logged)]
    if len(missed):
        rows = [{"ts": c["ts"], "run_id": c["run_id"], "agent": c["agent"], "component": "llm",
                 "error": str(c["error"])[:500], "recovery": "tried again"} for c in missed.to_dict("records")]
        store.append("failures", rows, keep_days=30)
    return len(missed)


class LLMClient:
    def __init__(self, store: StateStore, run_id: str, models: list[str], api_key: str | None = None, client=None,
                 max_retries: int = 2, breaker: int = 3, backoff: float = 1.5, sleep: Callable = time.sleep,
                 timeout: float = 25.0, enabled: bool = True):
        self.store, self.run_id, self.models = store, run_id, models
        self.max_retries, self.breaker, self.backoff, self.sleep = max_retries, breaker, backoff, sleep
        self.enabled, self.consecutive_failures, self.calls, self.failures = enabled, 0, 0, 0
        api_key = api_key or os.getenv("GROQ_API_KEY")
        self.client = client
        if self.client is None and enabled and api_key:
            try:
                self.client = make_groq_client(api_key, timeout)
            except Exception as exc:                  # library missing etc.
                logger.warning("Could not create the Groq client: %s", exc)

    def _now(self):
        import pandas as pd
        return pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")

    def _log_call(self, agent, purpose, model, status, attempts, latency, prompt, response, error):
        self.store.append("llm_calls", [{"ts": self._now(), "run_id": self.run_id, "agent": agent, "purpose": purpose,
                                         "model": model, "status": status, "attempts": attempts,
                                         "latency_ms": latency, "prompt": prompt[:4000],
                                         "response": (response or "")[:4000], "error": error}],
                          keep_days=30)

    def _fail(self, agent, error, recovery):
        self.failures += 1
        self.store.append("failures", [{"ts": self._now(), "run_id": self.run_id, "agent": agent,
                                        "component": "llm", "error": str(error)[:500], "recovery": recovery}],
                          keep_days=30)

    def generate(self, agent: str, purpose: str, system: str, prompt: str, fallback: Callable[[], str],
                 validate: Callable[[str], bool] | None = None, max_tokens: int = 900,
                 temperature: float = 0.3) -> LLMResult:
        self.calls += 1
        t0 = time.time()
        if not self.enabled or self.client is None:
            reason = "disabled" if not self.enabled else "no_api_key_or_client"
            return self._fallback(agent, purpose, prompt, reason, 0, 0, fallback)
        if self.consecutive_failures >= self.breaker:
            return self._fallback(agent, purpose, prompt, "skipped_circuit_open", 0, 0, fallback)

        attempts, last_error = 0, None
        for model in self.models:
            for attempt in range(self.max_retries + 1):
                attempts += 1
                try:
                    resp = self.client.chat.completions.create(
                        model=model, temperature=temperature, max_tokens=max_tokens,
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
                    text = (resp.choices[0].message.content or "").strip()
                    if len(text) < 30:
                        raise ValueError("empty or too-short response")
                    if validate is not None and not validate(text):
                        raise ValueError("response failed the grounding check")
                    latency = int((time.time() - t0) * 1000)
                    self.consecutive_failures = 0
                    self._log_call(agent, purpose, model, "ok", attempts, latency, prompt, text, None)
                    return LLMResult(text, True, "ok", model, attempts, latency)
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    self._log_call(agent, purpose, model, "error", attempts, int((time.time() - t0) * 1000),
                                   prompt, None, last_error)
                    permanent = any(h in last_error.lower() for h in PERMANENT_HINTS)
                    if permanent or "grounding" in last_error or attempt == self.max_retries:
                        if model != self.models[-1]:          # the last failure is logged with the fallback below
                            self._fail(agent, last_error, "tried the next model")
                        break                       # next model in the chain
                    self._fail(agent, last_error, "tried again")
                    self.sleep(self.backoff * (2 ** attempt))
        self.consecutive_failures += 1
        return self._fallback(agent, purpose, prompt, "all_models_failed", attempts,
                              int((time.time() - t0) * 1000), fallback, last_error)

    def _fallback(self, agent, purpose, prompt, status, attempts, latency, fallback, error=None):
        text = fallback()
        self._log_call(agent, purpose, None, f"fallback:{status}", attempts, latency, prompt, text, error)
        if status != "disabled":
            self._fail(agent, error or status, "template used")
        return LLMResult(text, False, f"fallback:{status}", None, attempts, latency, error)
