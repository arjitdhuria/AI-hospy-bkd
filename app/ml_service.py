"""Loads the active trained model and serves predictions to the API."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from ml.preprocess import load_descriptions, load_meta, symptom_label
from ml.train import MODELS_DIR, read_registry, train

log = logging.getLogger("aihealth.ml")

URGENCY_LABELS = {
    1: "Emergency – seek immediate care",
    2: "Very urgent – see a doctor within hours",
    3: "Urgent – see a doctor within 24 hours",
    4: "Standard – book an appointment",
    5: "Non-urgent – routine care",
}
DISCLAIMER = ("This is an AI-assisted early-warning result, not a medical diagnosis. "
              "If you have chest pain, breathing difficulty, weakness on one side, fainting or "
              "severe bleeding, call 112 or go to the nearest emergency department now.")


class ModelService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.bundle: Optional[dict] = None
        self.card: Optional[dict] = None
        self.error: Optional[str] = None
        self.meta = load_meta()
        self.descriptions = load_descriptions()

    # ------------------------------------------------------------------ loading
    def load(self, allow_retrain: bool = True) -> None:
        with self._lock:
            try:
                self._load_active()
            except Exception as exc:  # missing artifacts or incompatible scikit-learn version
                if not allow_retrain:
                    self.error = str(exc)
                    raise
                log.warning("Model could not be loaded (%s); training a fresh version ...", exc)
                print("No compatible trained model found - training one now (takes ~20 s) ...", flush=True)
                train(activate=True, quiet=True)
                self._load_active()
            self.error = None

    def _load_active(self) -> None:
        reg = read_registry()
        if not reg.get("active"):
            raise FileNotFoundError("no active model in registry")
        folder: Path = MODELS_DIR / reg["active"]
        bundle = joblib.load(folder / "model.joblib")
        bundle["model"].predict_proba(np.zeros((1, len(bundle["symptoms"])), dtype=np.int8))  # smoke test
        self.bundle = bundle
        self.card = json.loads((folder / "model_card.json").read_text())
        self.folder = folder

    @property
    def ready(self) -> bool:
        return self.bundle is not None

    # --------------------------------------------------------------- inference
    def symptoms(self) -> list[dict]:
        return [{"id": s, "label": symptom_label(s)} for s in self.bundle["symptoms"]]

    def predict(self, symptoms: list[str], dept_names: dict[str, str], top_k: int = 3) -> dict:
        index = {s: i for i, s in enumerate(self.bundle["symptoms"])}
        x = np.zeros((1, len(index)), dtype=np.int8)
        unknown = []
        for s in symptoms:
            key = s.strip().lower().replace(" ", "_")
            if key in index:
                x[0, index[key]] = 1
            else:
                unknown.append(s)
        if not x.any():
            raise ValueError("None of the selected symptoms are known to the model")

        proba = self.bundle["model"].predict_proba(x)[0]
        classes = self.bundle["classes"]
        order = np.argsort(proba)[::-1][:top_k]
        preds = []
        for i in order:
            disease = classes[i]
            row = self.meta.loc[disease]
            level = int(row.urgency_level)
            preds.append({
                "disease": disease,
                "probability": round(float(proba[i]), 4),
                "department_code": row.department_code,
                "department": dept_names.get(row.department_code, row.department_code),
                "urgency_level": level,
                "urgency_label": URGENCY_LABELS[level],
                "description": self.descriptions.get(disease, ""),
            })
        # Safety rule: escalate to the most urgent level among plausible candidates (p >= 15 %).
        plausible = [p for p in preds if p["probability"] >= 0.15] or preds[:1]
        level = min(p["urgency_level"] for p in plausible)
        top = preds[0]
        return {
            "model_version": self.bundle["version"],
            "predictions": preds,
            "recommended_department": top["department"],
            "recommended_department_code": top["department_code"],
            "urgency_level": level,
            "urgency_label": URGENCY_LABELS[level],
            "unknown_symptoms": unknown,
            "disclaimer": DISCLAIMER,
        }


model_service = ModelService()
