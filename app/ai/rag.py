"""Retrieval-augmented generation (RAG) knowledge base (project plan, Section 8.2 Stage 3).

Sources indexed (all stored in the project, so retrieval works offline):
  * knowledge/diseases.json     causes, usual treatment, medicine classes, self-care, when to see a doctor
  * ml/data/raw/symptom_Description.csv and symptom_precaution.csv (the training dataset's own texts)
  * knowledge/esi_guidelines.md Emergency Severity Index summary used to ground the triage level
  * knowledge/first_aid.md      first-aid steps shown in the emergency workflow
Retrieval uses a TF-IDF vector index (scikit-learn) with cosine similarity. Each passage keeps an id and
title so answers can cite their sources.
"""
from __future__ import annotations

import csv
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from app.ai.textnorm import normalize, term_regex

KB_DIR = Path(__file__).resolve().parent / "knowledge"
RAW_DIR = Path(__file__).resolve().parents[2] / "ml" / "data" / "raw"
DISEASE_FIXES = {
    "(vertigo) Paroymsal  Positional Vertigo": "Paroxysmal Positional Vertigo (BPPV)",
    "Peptic ulcer diseae": "Peptic ulcer disease",
    "Osteoarthristis": "Osteoarthritis",
    "Dimorphic hemmorhoids(piles)": "Haemorrhoids (piles)",
    "hepatitis A": "Hepatitis A",
}


@dataclass
class Passage:
    id: str
    kind: str          # disease | esi | first_aid
    title: str
    text: str
    disease: str | None = None
    source: str = ""

    def to_dict(self, score: float | None = None) -> dict:
        d = {"id": self.id, "kind": self.kind, "title": self.title, "text": self.text, "source": self.source}
        if score is not None:
            d["score"] = round(score, 3)
        return d


def _fix(name: str) -> str:
    name = re.sub(r"\s+", " ", name.strip())
    return DISEASE_FIXES.get(name, DISEASE_FIXES.get(name.strip(), name))


def _read_csv_pairs(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if row:
                out[_fix(row[0])] = [c.strip() for c in row[1:] if c.strip()]
    return out


def _md_sections(path: Path) -> list[tuple[str, str]]:
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"^##\s+", text, flags=re.M)
    sections = []
    for part in parts[1:]:
        title, _, body = part.partition("\n")
        sections.append((title.strip(), " ".join(body.split())))
    return sections


class KnowledgeBase:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.ready = False

    # ------------------------------------------------------------------ build
    def load(self) -> None:
        with self._lock:
            if self.ready:
                return
            from sklearn.feature_extraction.text import TfidfVectorizer

            data = json.loads((KB_DIR / "diseases.json").read_text(encoding="utf-8"))
            self.about = data["_about"]
            self.diseases: dict[str, dict] = data["diseases"]
            descriptions = {k: " ".join(v) for k, v in _read_csv_pairs(RAW_DIR / "symptom_Description.csv").items()}
            precautions = _read_csv_pairs(RAW_DIR / "symptom_precaution.csv")
            for name, doc in self.diseases.items():
                doc["description"] = descriptions.get(name, "")
                doc["dataset_precautions"] = [p[:1].upper() + p[1:] for p in precautions.get(name, [])]

            passages: list[Passage] = []
            for name, d in self.diseases.items():
                slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
                aka = ", ".join(a for a in d.get("aka", []) if a.isascii())
                src = "Project knowledge base (diseases.json) + training dataset descriptions"
                passages.append(Passage(f"{slug}:about", "disease", f"{name} – overview",
                                        f"{name} ({aka}). {d['description']} Causes: {d['causes']}", name, src))
                passages.append(Passage(f"{slug}:treatment", "disease", f"{name} – treatment",
                                        f"{name} treatment: {d['treatment']} Medicines: {'; '.join(d['medicines'])}.",
                                        name, src))
                care = d["self_care"] + d["dataset_precautions"]
                passages.append(Passage(f"{slug}:care", "disease", f"{name} – precautions",
                                        f"{name} precautions and self-care: {'; '.join(care)}. "
                                        f"When to see a doctor: {d['see_doctor']}", name, src))
            for title, body in _md_sections(KB_DIR / "esi_guidelines.md"):
                slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40]
                passages.append(Passage(f"esi:{slug}", "esi", f"ESI – {title}", body,
                                        source="ESI summary (esi_guidelines.md)"))
            for title, body in _md_sections(KB_DIR / "first_aid.md"):
                slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40]
                passages.append(Passage(f"firstaid:{slug}", "first_aid", title, body,
                                        source="First-aid guidance (first_aid.md)"))
            self.passages = passages
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                                              min_df=1)
            self.matrix = self.vectorizer.fit_transform([f"{p.title} {p.text}" for p in passages])
            self._name_patterns = []
            for name, d in self.diseases.items():
                terms = {name, re.sub(r"\s*\(.*?\)", "", name)} | set(d.get("aka", []))
                for t in terms:
                    if len(t.strip()) >= 2:
                        self._name_patterns.append((name, term_regex(t), len(t)))
            self._name_patterns.sort(key=lambda x: -x[2])
            self.first_aid = {title: body for title, body in _md_sections(KB_DIR / "first_aid.md")}
            self.ready = True

    # ------------------------------------------------------------------ query
    def retrieve(self, query: str, k: int = 4, kind: str | None = None, disease: str | None = None) -> list[dict]:
        self.load()
        from sklearn.metrics.pairwise import linear_kernel
        if not query.strip():
            return []
        q = self.vectorizer.transform([query])
        scores = linear_kernel(q, self.matrix)[0]
        order = scores.argsort()[::-1]
        out = []
        for i in order:
            p = self.passages[i]
            if kind and p.kind != kind:
                continue
            if disease and p.disease != disease:
                continue
            if scores[i] <= 0 and out:
                break
            out.append(p.to_dict(float(scores[i])))
            if len(out) >= k:
                break
        return out

    def find_disease(self, text: str) -> str | None:
        """Disease named in the patient's text ("what is the treatment for dengue?")."""
        self.load()
        norm = normalize(text)
        for name, pattern, _ in self._name_patterns:
            if pattern.search(norm):
                return name
        return None

    def disease_info(self, name: str) -> dict | None:
        self.load()
        d = self.diseases.get(name)
        if d is None:
            return None
        precautions = list(dict.fromkeys(d["self_care"] + d["dataset_precautions"]))
        return {"name": name, "description": d.get("description", ""), "causes": d["causes"],
                "treatment": d["treatment"], "medicines": d["medicines"], "precautions": precautions[:6],
                "see_doctor": d["see_doctor"]}

    def first_aid_for(self, title: str | None) -> dict | None:
        self.load()
        if title and title in self.first_aid:
            return {"title": title, "text": self.first_aid[title]}
        return None

    def first_aid_all(self) -> list[dict]:
        self.load()
        return [{"title": t, "text": b} for t, b in self.first_aid.items()]


kb = KnowledgeBase()
