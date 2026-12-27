"""Forecast with the current champions: every target comes from the model family that is best at it."""
import pandas as pd

from features.schema import TARGET_BASE
from training.registry import model_name


class ChampionForecaster:
    def __init__(self, models: dict, champions: dict):
        self.models, self.champions = models, champions["champions"]
        self.info = champions

    @classmethod
    def load(cls, registry):
        champions = registry.load_champions()
        if not champions:
            raise RuntimeError("No champions registered yet: run `python -m training.train` first")
        families = sorted(set(champions["champions"].values()))
        models = {}
        for fam in families:
            model, _ = registry.load(model_name(fam))
            if model is None:
                raise RuntimeError(f"Champion family '{fam}' is missing from the registry")
            models[fam] = model
        return cls(models, champions)

    def predict(self, history: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
        per_family = {fam: m.predict(history, rows) for fam, m in self.models.items()}
        out = pd.DataFrame(index=rows.index, columns=TARGET_BASE, dtype="float64")
        for target, fam in self.champions.items():
            out[target] = per_family[fam][target]
        return out
