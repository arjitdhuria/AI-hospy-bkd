"""Stage 3 - grounded triage classification (project plan, Section 8.2).

Inputs: the structured case from Stage 2, the trained ML model's candidate conditions, lab findings, and
passages retrieved from the ESI guideline summary and the disease knowledge base.

The ESI level is computed by explicit, explainable rules modelled on the ESI decision points (A: life-saving
intervention, B: high-risk / severe pain, C: expected resources). If an LLM is configured it may write the
explanation and propose a level, but the final level is the MORE urgent of the two, so the LLM can raise
urgency and never lower it. Any failure returns a safe "see a doctor in person" result (over-triage only).
"""
from __future__ import annotations

import json
import logging

from pydantic import ValidationError

from app.ai import texts
from app.ai.llm import llm
from app.ai.predictor import Predictor
from app.ai.rag import kb
from app.ai.schemas import CaseState, Condition, LLMTriage, TriageResult

log = logging.getLogger("aihealth.triage")

PLAUSIBLE = 0.15        # candidates at or above this probability are considered for urgency
LOW_CONFIDENCE = 0.30   # below this top probability the result is "see General Medicine in person"
HIGH_RISK_SYMPTOMS = {"chest_pain", "breathlessness", "altered_sensorium", "weakness_of_one_body_side",
                      "slurred_speech", "stomach_bleeding", "blood_in_sputum", "coma", "acute_liver_failure"}
CATEGORY = {1: "high_risk", 2: "high_risk", 3: "needs_consultation", 4: "needs_consultation", 5: "routine"}


def rule_esi(case: CaseState, conditions: list[dict], critical_findings: list[dict],
             abnormal_findings: list[dict]) -> tuple[int, list[str], bool]:
    """Returns (esi_level, reasons, low_confidence)."""
    reasons: list[str] = []
    level = 5
    if conditions:
        top = conditions[0]
        level = {1: 2, 2: 2, 3: 3, 4: 4, 5: 5}[top["urgency_hint"]]
        reasons.append(f"Most likely {top['disease']}, which usually needs "
                       f"{'urgent assessment' if top['urgency_hint'] <= 3 else 'a routine consultation'} "
                       f"(expected resources, ESI decision point C).")
        # Any other plausible candidate that is dangerous (urgency hint 1-2) escalates the case.
        dangerous = [c for c in conditions[1:] if c["probability"] >= PLAUSIBLE and c["urgency_hint"] <= 2]
        if dangerous:
            level = min(level, 2)
            reasons.append(f"{dangerous[0]['disease']} cannot be ruled out ({round(dangerous[0]['probability'] * 100)}%), "
                           "so the case is treated as high risk (ESI decision point B).")
    low_conf = bool(conditions) and conditions[0]["probability"] < LOW_CONFIDENCE
    if low_conf:
        level = min(level, 3)
        reasons.append("The likely cause is uncertain, so an in-person check is advised.")
    if not conditions:
        level = min(level, 3)
        reasons.append("Symptoms did not match a known pattern, so an in-person check is advised.")

    sev = case.severity
    high_risk_present = bool(HIGH_RISK_SYMPTOMS & set(case.symptoms))
    if sev is not None and sev >= 8 and high_risk_present:
        level = min(level, 2)
        reasons.append(f"Severe symptoms ({sev}/10) with a high-risk symptom (decision point B).")
    elif sev is not None and sev >= 7:
        level = min(level, 3)
        reasons.append(f"Severe symptoms ({sev}/10) usually need tests and should be seen within 24 hours.")
    elif sev is not None and sev >= 5:
        level = min(level, 4)
        reasons.append(f"Moderate symptoms ({sev}/10) usually need at least one test or examination.")
    elif sev is None:
        level = min(level, 4)
        reasons.append("Severity unknown, so a routine consultation is the minimum.")

    present = set(case.symptoms)
    if "dehydration" in present or ({"vomiting", "diarrhoea"} <= present and (sev or 0) >= 6):
        level = min(level, 3)
        reasons.append("Signs of dehydration may need IV fluids and tests (decision point C).")
    if "high_fever" in present and present & {"back_pain", "burning_micturition", "vomiting", "breathlessness"} \
            and (sev or 0) >= 6:
        level = min(level, 3)
        reasons.append("High fever with other organ symptoms needs tests the same day.")
    if present & {"bloody_stool"}:
        level = min(level, 3)
        reasons.append("Blood in the stool needs examination and tests.")

    if "high_fever" in case.symptoms and case.onset_days is not None and case.onset_days >= 3:
        level = min(level, 3)
        reasons.append("Fever lasting 3 days or more needs a doctor's check and tests.")
    if case.age_years is not None and (case.age_years < 1 or case.age_years >= 75) and \
            {"high_fever", "breathlessness", "vomiting", "diarrhoea"} & set(case.symptoms):
        level = min(level, 3)
        reasons.append("Higher risk because of age.")

    if critical_findings:
        level = min(level, 2)
        names = ", ".join(f["test"] for f in critical_findings)
        reasons.append(f"Critical lab value in the uploaded report: {names}.")
    elif abnormal_findings:
        level = min(level, 4)
        reasons.append("The uploaded report has results outside the typical range.")
    return level, reasons, low_conf


def _department(conditions: list[dict], low_conf: bool, findings_dept: str | None) -> str:
    if conditions and not low_conf:
        return conditions[0]["department_code"]
    return findings_dept or "GENMED"


def triage(case: CaseState, predictor: Predictor | None, findings: dict | None = None) -> TriageResult:
    findings = findings or {"critical": [], "abnormal": [], "department": None}
    try:
        return _triage(case, predictor, findings)
    except Exception as exc:  # any failure -> safer outcome
        log.exception("triage failed: %s", exc)
        return safe_fallback(case, predictor)


def safe_fallback(case: CaseState, predictor: Predictor | None, reason: str | None = None) -> TriageResult:
    return TriageResult(
        esi_level=3, category="needs_consultation", department_code="GENMED",
        rationale=[reason or "The assessment could not be completed safely, so an in-person check is advised."],
        fallback=True, model_version=predictor.version if predictor else "", trigger_source="fallback",
        precautions=["See a doctor in person today", "Go to the nearest hospital if you feel worse"])


def _triage(case: CaseState, predictor: Predictor | None, findings: dict) -> TriageResult:
    conditions = predictor.predict(case.symptoms) if predictor else []
    level, reasons, low_conf = rule_esi(case, conditions, findings["critical"], findings["abnormal"])
    dept = _department(conditions, low_conf, findings.get("department"))

    top = conditions[0]["disease"] if conditions and not low_conf else None
    info = kb.disease_info(top) if top else None
    labels = ", ".join(s.replace("_", " ") for s in case.symptoms)
    esi_passages = kb.retrieve(f"{labels} severity {case.severity or ''} {top or ''} resources triage", k=2, kind="esi")
    disease_passages = kb.retrieve(f"{top} {labels} treatment precautions", k=3, kind="disease",
                                   disease=top) if top else []
    sources = [{"id": p["id"], "title": p["title"], "source": p["source"]} for p in esi_passages + disease_passages]
    precautions = info["precautions"] if info else ["Rest and drink plenty of fluids",
                                                    "See a doctor if symptoms get worse"]

    result = TriageResult(
        esi_level=level, category=CATEGORY[level], department_code=dept, rationale=reasons,
        conditions=[Condition(**c) for c in conditions], precautions=precautions, disease_info=info,
        sources=sources, emergency=level <= 2, low_confidence=low_conf,
        model_version=predictor.version if predictor else "", trigger_source=(
            "report_critical_value" if findings["critical"] and level <= 2 else "esi_classification"))

    if llm.enabled:
        _llm_enrich(result, case, esi_passages + disease_passages)
    return result


def _llm_enrich(result: TriageResult, case: CaseState, passages: list[dict]) -> None:
    lang_name = {"en": "English", "hi": "Hindi", "pa": "Punjabi"}[case.language]
    system = (
        "You are a cautious triage assistant for an Indian hospital app. Use ONLY the evidence passages. "
        "Never give medicine doses or a definitive diagnosis. Return JSON with keys: esi_level (1-5), "
        "department_code (one of GENMED, CARDIO, NEURO, DERM, GASTRO, PULMO, ENDO, ORTHO, INFECT, ENT, URO, SURG, "
        "PAED, GYN), rationale (one sentence), precautions (list of up to 6 short items), answer (a short, kind "
        f"explanation for the patient in {lang_name}, max 120 words, ending with advice to consult the doctor)."
    )
    user = json.dumps({
        "case": {"symptoms": case.symptoms, "onset_days": case.onset_days, "severity_1_10": case.severity,
                 "age_years": case.age_years, "chief_complaint": case.chief_complaint,
                 "lab_findings": [f"{f['test']}: {f['value']} ({f['status']})" for f in case.report_findings][:10]},
        "ml_candidates": [c.model_dump() for c in result.conditions],
        "rule_based_esi_level": result.esi_level,
        "evidence": [{"id": p["id"], "text": p["text"]} for p in passages],
    }, ensure_ascii=False)
    data = llm.json(system, user)
    if not data:
        return
    try:
        out = LLMTriage.model_validate(data)
    except ValidationError as exc:
        log.warning("LLM triage output rejected by schema: %s", exc.errors()[:2])
        return
    result.llm_model = llm.model_name
    result.answer = out.answer
    if out.esi_level < result.esi_level:  # the LLM may only make the result MORE urgent
        result.rationale.append(f"The language model judged this more urgent (ESI {out.esi_level}): {out.rationale}")
        result.esi_level = out.esi_level
        result.category = CATEGORY[out.esi_level]
        result.emergency = out.esi_level <= 2
    if result.low_confidence and out.department_code:
        result.department_code = out.department_code
    if out.precautions:
        result.precautions = list(dict.fromkeys(out.precautions + result.precautions))[:8]


def summary_text(result: TriageResult, lang: str) -> str:
    urgency = texts.urgency(lang, result.esi_level)
    if result.fallback:
        return texts.t(lang, "fallback")
    if result.low_confidence:
        return texts.t(lang, "result_low_conf", urgency=urgency)
    return texts.t(lang, "result", dept=texts.dept_name(lang, result.department_code), urgency=urgency)
