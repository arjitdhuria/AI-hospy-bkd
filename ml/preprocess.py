"""Dataset validation and preprocessing for the AI-Health symptom model.

Source dataset: "Disease Prediction Using Machine Learning" symptom/disease table
(41 diseases x 132 binary symptoms), as redistributed in the public GitHub repository
itachi9604/healthcare-chatbot (originally published on Kaggle).

Known issues in the raw file that this module fixes:
  * column names with stray spaces ("spotting_ urination", "dischromic _patches")
  * a duplicated column ("fluid_overload" and "fluid_overload.1")
  * misspelled / padded disease names ("Peptic ulcer diseae", "Diabetes ")
  * 4,616 of 4,920 rows are exact duplicates -> deduplicated before any split,
    otherwise the test set leaks into training and accuracy is meaninglessly 100%.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parent
RAW_DIR = ML_DIR / "data" / "raw"
META_PATH = ML_DIR / "data" / "disease_meta.csv"

DISEASE_FIXES = {
    "(vertigo) Paroymsal  Positional Vertigo": "Paroxysmal Positional Vertigo (BPPV)",
    "Peptic ulcer diseae": "Peptic ulcer disease",
    "Osteoarthristis": "Osteoarthritis",
    "Dimorphic hemmorhoids(piles)": "Haemorrhoids (piles)",
    "hepatitis A": "Hepatitis A",
}
LABEL = "disease"


@dataclass
class CleanDataset:
    X: pd.DataFrame          # unique rows, binary symptom matrix
    y: pd.Series             # disease label per row
    symptoms: list[str]      # ordered feature names
    raw_rows: int
    duplicate_rows: int
    sha256: str


def clean_symptom_name(name: str) -> str:
    return "_".join(part for part in name.strip().replace(" ", "").split("_") if part)


def symptom_label(name: str) -> str:
    """Human-readable label: 'yellowish_skin' -> 'Yellowish skin'."""
    text = name.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = path or RAW_DIR / "Training.csv"
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df


def validate(df: pd.DataFrame) -> None:
    if "prognosis" not in df.columns:
        raise ValueError("dataset must contain a 'prognosis' label column")
    features = df.drop(columns=["prognosis"])
    if features.isna().any().any():
        raise ValueError("dataset contains missing symptom values")
    if not set(np.unique(features.values)).issubset({0, 1}):
        raise ValueError("symptom columns must be binary (0/1)")
    if df["prognosis"].nunique() < 2:
        raise ValueError("need at least two diseases to train")


def preprocess(df: pd.DataFrame) -> CleanDataset:
    validate(df)
    raw_rows = len(df)
    df = df.copy()
    df["prognosis"] = df["prognosis"].astype(str).str.strip().replace(DISEASE_FIXES)
    df = df.rename(columns={"prognosis": LABEL})

    # Normalise column names and merge duplicates (OR of the two columns).
    features = df.drop(columns=[LABEL])
    features.columns = [clean_symptom_name(c.split(".")[0]) for c in features.columns]
    features = features.T.groupby(level=0, sort=False).max().T.astype("int8")

    data = pd.concat([features, df[LABEL]], axis=1)
    data = data[features.sum(axis=1) > 0]            # drop rows with no symptoms
    unique = data.drop_duplicates().reset_index(drop=True)

    digest = hashlib.sha256(pd.util.hash_pandas_object(unique, index=False).values.tobytes()).hexdigest()
    return CleanDataset(
        X=unique.drop(columns=[LABEL]),
        y=unique[LABEL],
        symptoms=list(features.columns),
        raw_rows=raw_rows,
        duplicate_rows=raw_rows - len(unique),
        sha256=digest,
    )


def load_meta() -> pd.DataFrame:
    meta = pd.read_csv(META_PATH)
    return meta.set_index("disease")


def load_severity() -> dict[str, int]:
    sev = pd.read_csv(RAW_DIR / "Symptom_severity.csv", header=None, names=["symptom", "weight"])
    return {clean_symptom_name(s): int(w) for s, w in zip(sev.symptom, sev.weight)}


def load_descriptions() -> dict[str, str]:
    d = pd.read_csv(RAW_DIR / "symptom_Description.csv", header=None, names=["disease", "text"])
    return {DISEASE_FIXES.get(k.strip(), k.strip()): v.strip() for k, v in zip(d.disease, d.text)}


def symptom_dropout(X: np.ndarray, y: np.ndarray, copies: int, keep_min: float, keep_max: float,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Simulate patients who report only some of their symptoms.

    Each copy keeps a random fraction (keep_min..keep_max) of the row's positive
    symptoms; at least one symptom is always kept.
    """
    out_x, out_y = [X], [y]
    for _ in range(copies):
        aug = X.copy()
        for i in range(len(aug)):
            pos = np.flatnonzero(aug[i])
            if len(pos) <= 1:
                continue
            keep = max(1, int(round(len(pos) * rng.uniform(keep_min, keep_max))))
            drop = rng.choice(pos, size=len(pos) - keep, replace=False)
            aug[i, drop] = 0
        out_x.append(aug)
        out_y.append(y)
    return np.vstack(out_x), np.concatenate(out_y)
