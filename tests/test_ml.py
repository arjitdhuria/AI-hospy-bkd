"""Tests for the ML preprocessing pipeline."""
import numpy as np

from ml.preprocess import load_meta, load_raw, preprocess, symptom_dropout


def test_preprocess_removes_duplicates_and_fixes_columns():
    ds = preprocess(load_raw())
    assert ds.raw_rows == 4920
    assert len(ds.y) == ds.raw_rows - ds.duplicate_rows
    assert not ds.X.duplicated().all()
    assert "fluid_overload" in ds.symptoms and "fluid_overload.1" not in ds.symptoms
    assert all(" " not in s for s in ds.symptoms)
    assert set(np.unique(ds.X.values)) <= {0, 1}


def test_every_disease_has_department_and_urgency():
    ds = preprocess(load_raw())
    meta = load_meta()
    assert set(ds.y) <= set(meta.index)
    assert meta.urgency_level.between(1, 5).all()


def test_symptom_dropout_keeps_at_least_one_symptom():
    rng = np.random.default_rng(0)
    X = np.array([[1, 1, 1, 0], [0, 1, 0, 1]], dtype=np.int8)
    y = np.array(["a", "b"])
    Xa, ya = symptom_dropout(X, y, copies=20, keep_min=0.1, keep_max=0.2, rng=rng)
    assert len(Xa) == 42 and len(ya) == 42
    assert (Xa.sum(axis=1) >= 1).all()
    assert ((Xa - np.vstack([X] * 21)) <= 0).all()  # never adds symptoms
