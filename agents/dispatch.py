"""Ask GitHub Actions for an extra training run (the Drift Agent's 'retrain' action)."""
import logging
import os

import requests

logger = logging.getLogger(__name__)


def make_dispatcher(enabled: bool):
    def dispatch(reason: str) -> dict:
        repo, token = os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_TOKEN")
        if not enabled or not repo or not token:
            why = "dispatch disabled" if not enabled else "GITHUB_REPOSITORY/GITHUB_TOKEN not set"
            return {"status": "dry_run", "detail": f"{why}: retraining would be requested ({reason})"}
        try:
            r = requests.post(f"https://api.github.com/repos/{repo}/dispatches", timeout=20,
                              headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                              json={"event_type": "drift-retrain", "client_payload": {"reason": reason[:200]}})
            ok = r.status_code == 204
            return {"status": "dispatched" if ok else "failed", "detail": f"HTTP {r.status_code}"}
        except requests.RequestException as exc:
            return {"status": "failed", "detail": str(exc)[:200]}
    return dispatch
