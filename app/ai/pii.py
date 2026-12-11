"""De-identification (PII masking) before any text reaches the AI layer (project plan, Section 6.4 step 3).

Regex rules mask government IDs (Aadhaar, PAN, ABHA), phone numbers, e-mails, hospital IDs (UHID/MRN),
dates of birth, addresses and names that follow a label ("Patient Name:", "Mr.", "S/o" ...). The signed-in
patient's own name is always masked too. If spaCy and its English model are installed, PERSON entities
are masked as an extra layer (optional; the regex layer works without it).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

log = logging.getLogger("aihealth.pii")

_NAME_WORD = r"[A-Z][a-zA-Z.'-]*"
_NAME = rf"{_NAME_WORD}(?:[ \t]+{_NAME_WORD}){{0,3}}"
_INDIC_NAME = r"[\u0900-\u097F\u0A00-\u0A7F]+(?:[ \t]+[\u0900-\u097F\u0A00-\u0A7F]+){0,2}"

RULES: list[tuple[str, re.Pattern, str]] = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    ("abha", re.compile(r"\b\d{2}-\d{4}-\d{4}-\d{4}\b"), "[ABHA]"),
    ("aadhaar", re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)"), "[AADHAAR]"),
    ("pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN]"),
    ("phone", re.compile(r"(?<![\d.])(?:\+?91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?![\d.])"), "[PHONE]"),
    ("labelled_id", re.compile(
        r"(?i)\b(UHID|MRN|MR\s?No|CR\s?No|IP\s?No|OP\s?No|OPD\s?No|Reg(?:istration)?\.?\s?No|Patient\s?ID|"
        r"Lab\s?No|Sample\s?ID|Bill\s?No|Receipt\s?No|Aadhaar(?:\s?No)?|ABHA(?:\s?(?:No|ID))?|PAN(?:\s?No)?|"
        r"Policy\s?No)\.?\s*[:#-]?\s*[A-Z0-9/-]{3,}"), r"\1: [ID]"),
    ("dob", re.compile(r"(?i)\b(D\.?O\.?B\.?|Date\s+of\s+Birth)\s*[:-]?\s*[\d/.-]{6,10}"), r"\1: [DOB]"),
    ("address", re.compile(r"(?im)\b(Address|Addr\.?|Residence)\s*[:-]\s*[^\n]{3,120}"), r"\1: [ADDRESS]"),
    ("labelled_name", re.compile(
        rf"(?i:\b(Patient(?:'s)?\s*Name|Patient|Name|Pt\.?\s*Name|Ref(?:erred)?\.?\s*By|Consultant|Father(?:'s)?\s*Name|"
        rf"Husband(?:'s)?\s*Name|Guardian))\s*[:-]\s*(?:(?i:Mr|Mrs|Ms|Miss|Master|Baby|Dr|Shri|Smt|Kumari)\.?\s*)?{_NAME}"),
        r"\1: [NAME]"),
    ("indic_labelled_name", re.compile(rf"(नाम|मरीज़ का नाम|मरीज का नाम|ਨਾਮ|ਮਰੀਜ਼ ਦਾ ਨਾਮ)\s*[:-]\s*{_INDIC_NAME}"),
     r"\1: [NAME]"),
    ("relation_name", re.compile(rf"\b(S/O|D/O|W/O|C/O|s/o|d/o|w/o|c/o)\.?\s*{_NAME}"), r"\1 [NAME]"),
    ("title_name", re.compile(rf"\b(Mr|Mrs|Ms|Miss|Dr|Shri|Smt|Kumari)\.?[ \t]+{_NAME}"), r"\1. [NAME]"),
]


@dataclass
class MaskResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


_nlp = None
_nlp_checked = False


def _spacy():
    global _nlp, _nlp_checked
    if not _nlp_checked:
        _nlp_checked = True
        try:
            import spacy  # optional dependency
            _nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
            log.info("spaCy NER enabled for PII masking")
        except Exception:  # not installed - regex layer only
            _nlp = None
    return _nlp


def mask(text: str, known_names: list[str] | None = None) -> MaskResult:
    counts: dict[str, int] = {}
    out = text or ""
    for key, pattern, repl in RULES:
        out, n = pattern.subn(repl, out)
        if n:
            counts[key] = counts.get(key, 0) + n
    for name in known_names or []:
        parts = [p for p in re.split(r"\s+", name.strip()) if len(p) >= 3]
        for token in sorted({name.strip(), *parts}, key=len, reverse=True):
            if len(token) < 3:
                continue
            out, n = re.subn(rf"(?i)(?<!\w){re.escape(token)}(?!\w)", "[NAME]", out)
            if n:
                counts["known_name"] = counts.get("known_name", 0) + n
    nlp = _spacy()
    if nlp is not None and out:
        try:
            doc = nlp(out[:20000])
            spans = [e for e in doc.ents if e.label_ == "PERSON" and "[" not in e.text]
            for ent in reversed(spans):
                out = out[:ent.start_char] + "[NAME]" + out[ent.end_char:]
            if spans:
                counts["ner_person"] = len(spans)
        except Exception as exc:  # never let NER failure block the pipeline
            log.warning("spaCy masking failed: %s", exc)
    return MaskResult(out, counts)
