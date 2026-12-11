"""Reads common lab values out of report text and flags results outside typical adult reference ranges.

Reference ranges differ between labs; where the report prints its own range the patient should trust that.
These ranges are typical adult values used only to highlight results worth discussing with a doctor.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# key, display name, aliases (regex), unit, low, high, critical_low, critical_high, dept_low, dept_high, meaning_low, meaning_high
TESTS = [
    ("hb", "Haemoglobin", r"h(?:a)?emoglobin|\bhb\b|\bhgb\b", "g/dL", 12.0, 17.0, 7.0, 20.0, "GENMED", "GENMED",
     "may indicate anaemia", "can be seen with dehydration or lung/heart conditions"),
    ("wbc", "White blood cells (TLC)", r"total\s+(?:leu[ck]ocyte|wbc)\s+count|\btlc\b|\bwbc\b|white\s+blood\s+cells?",
     "/µL", 4000, 11000, 1000, 30000, "GENMED", "INFECT",
     "low immunity cells; seen in some viral infections", "often a sign of infection or inflammation"),
    ("platelets", "Platelet count", r"platelets?(?:\s+count)?|\bplt\b", "/µL", 150000, 450000, 20000, 1000000,
     "INFECT", "GENMED", "low platelets; common in dengue and some infections", "high platelets"),
    ("fbs", "Fasting blood sugar", r"fasting\s+(?:blood\s+)?(?:sugar|glucose)|glucose[\s,-]*fasting|\bfbs\b",
     "mg/dL", 70, 100, 54, 400, "ENDO", "ENDO", "low blood sugar", "above normal; 126 or more suggests diabetes"),
    ("ppbs", "Post-meal blood sugar", r"post\s*prandial|\bppbs\b|\bpp\s+sugar", "mg/dL", 70, 140, 54, 400,
     "ENDO", "ENDO", "low blood sugar", "above normal; 200 or more suggests diabetes"),
    ("rbs", "Random blood sugar", r"random\s+(?:blood\s+)?(?:sugar|glucose)|\brbs\b", "mg/dL", 70, 140, 54, 400,
     "ENDO", "ENDO", "low blood sugar", "high blood sugar"),
    ("hba1c", "HbA1c", r"hba1c|glycated\s+h(?:a)?emoglobin|glycosylated", "%", 4.0, 5.7, None, 12.0,
     "ENDO", "ENDO", "low", "5.7-6.4 suggests prediabetes, 6.5 or more suggests diabetes"),
    ("creatinine", "Serum creatinine", r"(?:serum\s+)?creatinine", "mg/dL", 0.6, 1.3, None, 4.0, "URO", "URO",
     "low", "may indicate reduced kidney function"),
    ("urea", "Blood urea", r"blood\s+urea|\burea\b|\bbun\b", "mg/dL", 15, 45, None, 150, "URO", "URO",
     "low", "may indicate kidney strain or dehydration"),
    ("bilirubin", "Total bilirubin", r"(?:total|serum)\s+bilirubin|bilirubin[\s,-]*total|bilirubin", "mg/dL", 0.2, 1.2,
     None, 10.0, "GASTRO", "GASTRO", "low", "high bilirubin causes jaundice"),
    ("alt", "SGPT / ALT", r"sgpt|\balt\b|alanine", "U/L", 0, 56, None, 1000, "GASTRO", "GASTRO", "low",
     "raised liver enzyme"),
    ("ast", "SGOT / AST", r"sgot|\bast\b|aspartate", "U/L", 0, 40, None, 1000, "GASTRO", "GASTRO", "low",
     "raised liver enzyme"),
    ("cholesterol", "Total cholesterol", r"(?:total|serum)\s+cholesterol|cholesterol[\s,-]*total", "mg/dL", 0, 200,
     None, None, "CARDIO", "CARDIO", "low", "high cholesterol raises heart risk"),
    ("ldl", "LDL cholesterol", r"\bldl\b", "mg/dL", 0, 130, None, None, "CARDIO", "CARDIO", "low",
     "high 'bad' cholesterol"),
    ("triglycerides", "Triglycerides", r"triglycerides?", "mg/dL", 0, 150, None, 1000, "CARDIO", "CARDIO", "low",
     "high triglycerides"),
    ("tsh", "TSH", r"\btsh\b|thyroid\s+stimulating", "mIU/L", 0.4, 4.5, None, None, "ENDO", "ENDO",
     "may indicate an overactive thyroid", "may indicate an underactive thyroid"),
    ("sodium", "Sodium", r"sodium|\bna\+?\b", "mmol/L", 135, 145, 120, 160, "GENMED", "GENMED", "low sodium",
     "high sodium"),
    ("potassium", "Potassium", r"potassium|\bk\+?\b", "mmol/L", 3.5, 5.1, 2.8, 6.2, "GENMED", "GENMED",
     "low potassium", "high potassium"),
    ("vitd", "Vitamin D", r"vitamin\s*(?:d3?|0)\b|25[\s-]*oh", "ng/mL", 30, 100, None, None, "GENMED", "GENMED",
     "vitamin D deficiency", "high"),
    ("b12", "Vitamin B12", r"vitamin\s*b\s*12|\bb12\b|cobalamin", "pg/mL", 200, 900, None, None, "GENMED", "GENMED",
     "vitamin B12 deficiency", "high"),
    ("esr", "ESR", r"\besr\b|erythrocyte\s+sedimentation", "mm/hr", 0, 20, None, None, "GENMED", "GENMED", "low",
     "raised; a non-specific sign of inflammation"),
    ("crp", "CRP", r"\bcrp\b|c[\s-]*reactive\s+protein", "mg/L", 0, 6, None, None, "GENMED", "GENMED", "low",
     "raised; a sign of inflammation or infection"),
    ("uric", "Uric acid", r"uric\s+acid", "mg/dL", 3.5, 7.2, None, None, "ORTHO", "ORTHO", "low",
     "high uric acid (gout risk)"),
]

QUALITATIVE = [  # key, display, regex, department, meaning
    ("dengue", "Dengue test (NS1 / IgM)", r"dengue|\bns1\b", "INFECT", "suggests dengue infection"),
    ("malaria", "Malaria test", r"malaria|plasmodium|\bmp\b|vivax|falciparum", "INFECT", "suggests malaria"),
    ("typhoid", "Typhoid test (Widal / Typhidot)", r"widal|typhidot|typhoid|salmonella", "INFECT",
     "may suggest typhoid; Widal alone is often unreliable"),
    ("hbsag", "Hepatitis B (HBsAg)", r"hbsag|hepatitis\s+b", "GASTRO", "suggests hepatitis B infection"),
    ("hcv", "Hepatitis C (anti-HCV)", r"\bhcv\b|hepatitis\s+c", "GASTRO", "suggests hepatitis C exposure"),
    ("hiv", "HIV test", r"\bhiv\b", "INFECT", "needs confirmation and counselling at an ICTC/ART centre"),
    ("covid", "COVID-19 test", r"covid|sars[\s-]*cov[\s-]*2", "PULMO", "suggests COVID-19"),
    ("tb", "TB test", r"\bafb\b|genexpert|\bcbnaat\b|tuberculosis", "PULMO", "suggests tuberculosis"),
]
POSITIVE = re.compile(r"\b(positive|reactive|detected|present|seen)\b", re.I)
NEGATIVE = re.compile(r"\b(negative|non[\s-]*reactive|not\s+detected|absent|not\s+seen)\b", re.I)
_NUM = r"(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)"


@dataclass
class Finding:
    key: str
    test: str
    value: float | str
    unit: str
    status: str           # low | normal | high | critical_low | critical_high | positive | negative
    reference: str
    meaning: str
    department: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _normalise_count(key: str, value: float, line: str) -> float:
    """WBC/platelets are often printed as 7.5 (x10^3/µL) or '1.5 lakh'."""
    low = line.lower()
    if key in ("wbc", "platelets"):
        if "lakh" in low or "lac" in low:
            return value * 100000
        if value < 1000:
            return value * 1000
    return value


def _status_word(text: str) -> str | None:
    """First result word in the text: in "NS1 Antigen  Positive   Negative" the result is Positive and the
    second word is only the printed reference."""
    pos, neg = POSITIVE.search(text), NEGATIVE.search(text)
    if pos and neg:
        return "positive" if pos.start() < neg.start() else "negative"
    return "positive" if pos else ("negative" if neg else None)


def analyse(text: str) -> list[Finding]:
    findings: dict[str, Finding] = {}
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    for i, line in enumerate(lines):
        low = line.lower()
        # Some PDFs put each table cell on its own line: also look at the next two lines for the value.
        ahead = " ".join([low] + [ln.lower() for ln in lines[i + 1:i + 3]])
        for key, name, alias, unit, lo, hi, clo, chi, dlo, dhi, mlo, mhi in TESTS:
            if key in findings:
                continue
            if key == "hb" and re.search(r"a1c|glycat|glycos", low):
                continue
            am = re.search(rf"(?:{alias})", low)
            if not am:
                continue
            m = re.search(rf"(?:{alias})[^\d\n]{{0,40}}?{_NUM}", low)
            if not m:
                rest = low[am.end():]
                if re.search(r"[a-z]{3,}", rest.replace("count", "").replace("total", "")):
                    continue  # the line continues with other words: not a table row waiting for a value
                m = re.search(rf"(?:{alias})[^\d]{{0,40}}?{_NUM}", ahead)
                if not m:
                    continue
            try:
                value = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            value = _normalise_count(key, value, low)
            if clo is not None and value < clo:
                status, meaning, dept = "critical_low", mlo, dlo
            elif chi is not None and value > chi:
                status, meaning, dept = "critical_high", mhi, dhi
            elif value < lo:
                status, meaning, dept = "low", mlo, dlo
            elif value > hi:
                status, meaning, dept = "high", mhi, dhi
            else:
                status, meaning, dept = "normal", "within the typical range", "GENMED"
            ref = f"{lo:g}-{hi:g} {unit}" if lo else f"below {hi:g} {unit}"
            findings[key] = Finding(key, name, int(value) if float(value).is_integer() else round(value, 2), unit,
                                    status, ref, meaning, dept)
        for key, name, alias, dept, meaning in QUALITATIVE:
            if key in findings:
                continue
            am = re.search(alias, low)
            if not am:
                continue
            word = _status_word(low[am.end():]) or _status_word(" ".join(ln.lower() for ln in lines[i + 1:i + 2]))
            if word == "negative":
                findings[key] = Finding(key, name, "negative", "", "negative", "negative", "not detected", "GENMED")
            elif word == "positive":
                findings[key] = Finding(key, name, "positive", "", "positive", "negative", meaning, dept)
    return list(findings.values())


def abnormal(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.status not in ("normal", "negative")]


def critical(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.status.startswith("critical")]


def suggested_department(findings: list[Finding]) -> str | None:
    order = {"critical_low": 0, "critical_high": 0, "positive": 1, "high": 2, "low": 2}
    flagged = sorted(abnormal(findings), key=lambda f: order.get(f.status, 3))
    return flagged[0].department if flagged else None
