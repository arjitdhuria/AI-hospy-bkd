"""Adapter around the Module 01 trained model so the agent can use it without the web layer."""
from __future__ import annotations

import threading

import numpy as np


class Predictor:
    def __init__(self, bundle: dict, meta) -> None:
        self.bundle = bundle
        self.model = bundle["model"]
        self.vocab: list[str] = list(bundle["symptoms"])
        self.classes: list[str] = list(bundle["classes"])
        self.version: str = bundle.get("version", "?")
        self.meta = meta  # DataFrame indexed by disease: department_code, urgency_level
        self._index = {s: i for i, s in enumerate(self.vocab)}
        self._profiles: dict[str, dict[str, float]] | None = None
        self._lock = threading.Lock()

    def predict(self, symptom_ids: list[str], top_k: int = 3) -> list[dict]:
        x = np.zeros((1, len(self.vocab)), dtype=np.int8)
        for s in symptom_ids:
            if s in self._index:
                x[0, self._index[s]] = 1
        if not x.any():
            return []
        proba = self.model.predict_proba(x)[0]
        model_classes = list(getattr(self.model, "classes_", self.classes))
        order = np.argsort(proba)[::-1][:top_k]
        out = []
        for i in order:
            disease = model_classes[i]
            row = self.meta.loc[disease]
            out.append({"disease": disease, "probability": round(float(proba[i]), 4),
                        "department_code": row.department_code, "urgency_hint": int(row.urgency_level)})
        return out

    @property
    def profiles(self) -> dict[str, dict[str, float]]:
        """How often each symptom appears for each disease in the (deduplicated) training data."""
        with self._lock:
            if self._profiles is None:
                from ml.preprocess import load_raw, preprocess
                data = preprocess(load_raw())
                frame = data.X.copy()
                frame["_d"] = data.y.values
                means = frame.groupby("_d").mean()
                self._profiles = {d: {s: float(v) for s, v in row.items() if v > 0} for d, row in means.iterrows()}
            return self._profiles

    def discriminating_symptoms(self, candidates: list[str], exclude: set[str], n: int = 6) -> list[str]:
        """Symptoms that best separate the candidate diseases (asked as a follow-up question)."""
        profiles = self.profiles
        scores: dict[str, float] = {}
        for s in self.vocab:
            if s in exclude:
                continue
            vals = [profiles.get(d, {}).get(s, 0.0) for d in candidates]
            if max(vals) < 0.5:
                continue
            scores[s] = max(vals) - min(vals) + 0.1 * max(vals)
        return [s for s, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:n]]


def from_model_service(service) -> Predictor | None:
    if not service.ready:
        return None
    return Predictor(service.bundle, service.meta)


def from_disk() -> Predictor:
    """Used by tests and scripts: load the active model version directly."""
    import joblib
    from ml.preprocess import load_meta
    from ml.train import MODELS_DIR, read_registry
    reg = read_registry()
    bundle = joblib.load(MODELS_DIR / reg["active"] / "model.joblib")
    return Predictor(bundle, load_meta())
