"""Training pipeline for the AI-Health symptom model (Module 01).

Pipeline:  dataset validation -> preprocessing/deduplication -> stratified
train/test split -> symptom-dropout augmentation -> 4-fold model comparison ->
final training -> held-out evaluation -> versioned model artifact + model card.

Run from the backend folder:
    python -m ml.train            # trains and activates a new version
    python -m ml.train --no-activate
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB

from ml.preprocess import load_raw, preprocess, symptom_dropout, load_meta

ML_DIR = Path(__file__).resolve().parent
ARTIFACTS = ML_DIR / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
REGISTRY = ARTIFACTS / "registry.json"
SEED = 42

# Patients rarely report every symptom: evaluation on "partial" input keeps
# 40-70 % of each held-out case's symptoms. This is the headline metric.
PARTIAL_KEEP = (0.4, 0.7)


def candidates() -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=3000, C=3.0),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "bernoulli_naive_bayes": BernoulliNB(alpha=0.5),
    }


def evaluate(model, X: np.ndarray, y: np.ndarray, rng: np.random.Generator, repeats: int = 10) -> dict:
    full_pred = model.predict(X)
    Xp, yp = symptom_dropout(X, y, copies=repeats, keep_min=PARTIAL_KEEP[0], keep_max=PARTIAL_KEEP[1], rng=rng)
    Xp, yp = Xp[len(X):], yp[len(y):]  # partial copies only
    part_pred = model.predict(Xp)
    proba = model.predict_proba(Xp)
    return {
        "full_symptoms": {
            "accuracy": round(float(accuracy_score(y, full_pred)), 4),
            "macro_f1": round(float(f1_score(y, full_pred, average="macro")), 4),
            "cases": int(len(y)),
        },
        "partial_symptoms": {
            "accuracy": round(float(accuracy_score(yp, part_pred)), 4),
            "macro_f1": round(float(f1_score(yp, part_pred, average="macro")), 4),
            "top3_accuracy": round(float(top_k_accuracy_score(yp, proba, k=3, labels=model.classes_)), 4),
            "cases": int(len(yp)),
        },
        "_partial_pred": (yp, part_pred),
    }


def next_version() -> str:
    reg = read_registry()
    return f"v{len(reg['versions']) + 1}"


def read_registry() -> dict:
    if REGISTRY.exists():
        return json.loads(REGISTRY.read_text())
    return {"active": None, "versions": []}


def save_confusion_matrix(y_true, y_pred, labels, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(11, 10), dpi=110)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalised confusion matrix – held-out test set, partial symptoms")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def train(activate: bool = True, quiet: bool = False) -> dict:
    log = (lambda *a: None) if quiet else print
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    log("1/6  Loading and validating dataset ...")
    ds = preprocess(load_raw())
    meta = load_meta()
    missing = sorted(set(ds.y) - set(meta.index))
    if missing:
        raise ValueError(f"disease_meta.csv has no department/urgency for: {missing}")
    log(f"     {ds.raw_rows} raw rows -> {len(ds.y)} unique cases "
        f"({ds.duplicate_rows} duplicates removed), {ds.y.nunique()} diseases, {len(ds.symptoms)} symptoms")

    X, y = ds.X.values.astype(np.int8), ds.y.values
    log("2/6  Stratified train/test split (75/25 of unique cases) ...")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)

    log("3/6  4-fold cross-validated model comparison (with symptom-dropout augmentation) ...")
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    comparison = {}
    for name, est in candidates().items():
        scores = []
        for tr_idx, va_idx in skf.split(X_tr, y_tr):
            Xa, ya = symptom_dropout(X_tr[tr_idx], y_tr[tr_idx], copies=15, keep_min=0.3, keep_max=1.0,
                                     rng=np.random.default_rng(SEED))
            m = type(est)(**est.get_params()).fit(Xa, ya)
            r = evaluate(m, X_tr[va_idx], y_tr[va_idx], np.random.default_rng(SEED + 1), repeats=5)
            scores.append(r["partial_symptoms"]["macro_f1"])
        comparison[name] = {"cv_partial_macro_f1_mean": round(float(np.mean(scores)), 4),
                            "cv_partial_macro_f1_std": round(float(np.std(scores)), 4)}
        log(f"     {name:24s} macro-F1 (partial symptoms) = {np.mean(scores):.3f} ± {np.std(scores):.3f}")
    best = max(comparison, key=lambda k: comparison[k]["cv_partial_macro_f1_mean"])
    log(f"     selected: {best}")

    log("4/6  Training final model on the training split ...")
    Xa, ya = symptom_dropout(X_tr, y_tr, copies=15, keep_min=0.3, keep_max=1.0, rng=np.random.default_rng(SEED))
    model = candidates()[best].fit(Xa, ya)

    log("5/6  Evaluating on the held-out test set ...")
    results = evaluate(model, X_te, y_te, np.random.default_rng(SEED + 2))
    yp, pp = results.pop("_partial_pred")
    log(f"     full symptoms:    accuracy {results['full_symptoms']['accuracy']:.3f}")
    log(f"     partial symptoms: accuracy {results['partial_symptoms']['accuracy']:.3f}, "
        f"top-3 {results['partial_symptoms']['top3_accuracy']:.3f}")

    log("6/6  Saving versioned artifacts ...")
    version = next_version()
    out = MODELS_DIR / version
    out.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bundle = {"model": model, "symptoms": ds.symptoms, "classes": list(model.classes_),
              "version": version, "trained_at": trained_at}
    joblib.dump(bundle, out / "model.joblib")
    save_confusion_matrix(yp, pp, sorted(set(y)), out / "confusion_matrix.png")

    card = {
        "version": version,
        "trained_at": trained_at,
        "algorithm": best,
        "task": "Multi-class disease prediction from binary symptom indicators; "
                "disease is then mapped to a department and an urgency hint.",
        "dataset": {
            "name": "Disease Prediction Using Machine Learning (41 diseases, 132 symptoms)",
            "source": "github.com/itachi9604/healthcare-chatbot (Data/Training.csv), originally published on Kaggle",
            "raw_rows": ds.raw_rows,
            "duplicate_rows_removed": ds.duplicate_rows,
            "unique_cases": int(len(ds.y)),
            "train_cases": int(len(y_tr)),
            "test_cases": int(len(y_te)),
            "diseases": int(ds.y.nunique()),
            "symptoms": len(ds.symptoms),
            "sha256": ds.sha256,
        },
        "preprocessing": [
            "Fixed malformed column names and merged the duplicated 'fluid_overload' column",
            "Normalised disease names (spelling, whitespace)",
            "Removed exact duplicate rows before splitting to prevent train/test leakage",
            "Stratified 75/25 split of unique cases",
            "Symptom-dropout augmentation of the training split (15 copies keeping 30-100% of symptoms)",
        ],
        "model_comparison": comparison,
        "metrics": results,
        "evaluation_note": "Partial-symptom evaluation keeps 40-70% of each held-out case's symptoms "
                           "(10 random variants per case) to mimic incomplete patient reports.",
        "limitations": [
            "Small public dataset with only a few unique symptom patterns per disease; real patients are more varied.",
            "Department and urgency mapping (data/disease_meta.csv) is a project heuristic, not clinically validated ESI triage.",
            "Not a diagnostic device: output is decision support / early warning only.",
        ],
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "training_seconds": round(time.time() - t0, 2),
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=2))

    reg = read_registry()
    reg["versions"].append({"version": version, "trained_at": trained_at, "algorithm": best,
                            "partial_accuracy": results["partial_symptoms"]["accuracy"]})
    if activate:
        reg["active"] = version
    REGISTRY.write_text(json.dumps(reg, indent=2))
    log(f"Done: model {version} saved to {out}{' and activated' if activate else ''} "
        f"({card['training_seconds']} s)")
    return card


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the AI-Health symptom model")
    ap.add_argument("--no-activate", action="store_true", help="save the new version without making it active")
    args = ap.parse_args()
    train(activate=not args.no_activate)
