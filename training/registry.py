"""Model registry with a 'promote only if better' rule.

LocalRegistry      : files under models/registry/<name>/v<N>/  (used in tests and as an offline fallback)
HopsworksRegistry  : the Hopsworks Model Registry (the production one)

Both expose the same methods, so training and the agents do not care which one they talk to.
The newest registered version of a model is always the current champion, because training only
registers a new version when it beats the one already there.
"""
import json
import logging
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from training.lstm import LSTMModel
from training.models import ForestModel, RidgeModel, SarimaxModel

logger = logging.getLogger(__name__)

MODEL_CLASSES = {"ridge": RidgeModel, "rf": ForestModel, "sarimax": SarimaxModel, "lstm": LSTMModel}
CHAMPIONS_NAME = "agentweather_champions"


def model_name(family: str) -> str:
    return f"agentweather_{family}"


def _write_model(model, directory: Path, score: float, metrics: dict) -> None:
    model.save(directory)
    meta = {"kind": model.name, "score": score, "metrics": metrics,
            "saved_at": datetime.now(timezone.utc).isoformat()}
    (directory / "meta.json").write_text(json.dumps(meta, indent=2))


def load_model_dir(directory: str | Path):
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text())
    return MODEL_CLASSES[meta["kind"]].load(directory), meta


class LocalRegistry:
    def __init__(self, root: str | Path = "models/registry"):
        self.root = Path(root)

    def _versions(self, name: str) -> list[int]:
        base = self.root / name
        return sorted(int(p.name[1:]) for p in base.glob("v*") if p.name[1:].isdigit()) if base.exists() else []

    def latest_version(self, name: str) -> int | None:
        v = self._versions(name)
        return v[-1] if v else None

    def load(self, name: str):
        v = self.latest_version(name)
        return (None, None) if v is None else load_model_dir(self.root / name / f"v{v}")

    def register(self, name: str, model, score: float, metrics: dict) -> int:
        version = (self.latest_version(name) or 0) + 1
        _write_model(model, self.root / name / f"v{version}", score, metrics)
        return version

    def save_champions(self, champions: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "champions.json").write_text(json.dumps(champions, indent=2))

    def load_champions(self) -> dict | None:
        p = self.root / "champions.json"
        return json.loads(p.read_text()) if p.exists() else None


class HopsworksRegistry:
    def __init__(self, project=None):
        if project is None:
            from features.store import connect_project
            project = connect_project()
        self.mr = project.get_model_registry()

    def _latest(self, name: str):
        try:
            models = self.mr.get_models(name)
        except Exception:                      # no model of that name yet
            return None
        return max(models, key=lambda m: m.version) if models else None

    def latest_version(self, name: str) -> int | None:
        m = self._latest(name)
        return m.version if m else None

    def load(self, name: str):
        m = self._latest(name)
        return (None, None) if m is None else load_model_dir(m.download())

    def _upload(self, name: str, writer, metrics: dict, description: str) -> int:
        tmp = Path(tempfile.mkdtemp(prefix="aw_model_"))
        try:
            writer(tmp)
            clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
            m = self.mr.python.create_model(name=name, metrics=clean, description=description)
            m.save(str(tmp))
            return m.version
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def register(self, name: str, model, score: float, metrics: dict) -> int:
        flat = {"score": score, **{k: v for k, v in metrics.items()}}
        return self._upload(name, lambda d: _write_model(model, d, score, metrics), flat,
                            f"{name}: validation score {score:.4f} (mean RMSE ratio vs naive baseline)")

    def save_champions(self, champions: dict) -> None:
        self._upload(CHAMPIONS_NAME, lambda d: (d / "champions.json").write_text(json.dumps(champions, indent=2)),
                     {"n_targets": len(champions.get("champions", {}))}, "Best model family per forecast target")

    def load_champions(self) -> dict | None:
        m = self._latest(CHAMPIONS_NAME)
        return json.loads((Path(m.download()) / "champions.json").read_text()) if m else None
