"""Data-quality log: every missing value, fallback and correction is recorded.

The log is stored with the features and shown on the dashboard, and it feeds
the 'issues and fixes' section of the project report.
"""
import logging

import pandas as pd

logger = logging.getLogger(__name__)


class DataQualityLog:
    COLUMNS = ["logged_at", "city", "stage", "column", "issue", "action", "count", "detail"]

    def __init__(self) -> None:
        self._rows: list[dict] = []

    def record(self, stage: str, issue: str, action: str, city: str | None = None,
               column: str | None = None, count: int | None = None,
               detail: str | None = None) -> None:
        self._rows.append({
            "logged_at": pd.Timestamp.now(tz="UTC"), "city": city, "stage": stage,
            "column": column, "issue": issue, "action": action,
            "count": count, "detail": detail,
        })
        logger.info("[dq:%s] %s | %s | %s", stage, city, issue, action)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self._rows, columns=self.COLUMNS)

    def __len__(self) -> int:
        return len(self._rows)
