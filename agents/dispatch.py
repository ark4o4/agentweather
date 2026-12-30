"""What the Drift Agent does on GitHub: ask for an extra training run, and alert the team with an issue."""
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


DRIFT_LABEL = "drift"


def make_notifier(enabled: bool):
    """Alert the team: open a 'drift' issue, or comment on the one that is still open.
    GitHub then emails everyone who watches the repository."""
    def notify(title: str, body: str) -> dict:
        repo, token = os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_TOKEN")
        if not enabled or not repo or not token:
            return {"status": "dry_run", "detail": "the team would be alerted with a GitHub issue"}
        url = f"https://api.github.com/repos/{repo}/issues"
        kw = {"timeout": 20, "headers": {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}}
        try:
            r = requests.get(url, params={"state": "open", "labels": DRIFT_LABEL}, **kw)
            still_open = r.json() if r.status_code == 200 else []
            if still_open:
                r = requests.post(f"{url}/{still_open[0]['number']}/comments", json={"body": f"**{title}**\n\n{body}"}, **kw)
            else:
                r = requests.post(url, json={"title": title, "body": body, "labels": [DRIFT_LABEL]}, **kw)
            if r.status_code != 201:
                return {"status": "failed", "detail": f"HTTP {r.status_code}"}
            return {"status": "sent", "detail": r.json().get("html_url", "")}
        except requests.RequestException as exc:
            return {"status": "failed", "detail": str(exc)[:200]}
    return notify
