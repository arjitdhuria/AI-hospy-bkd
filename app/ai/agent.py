"""Stage 2 - multi-turn assistant agent, wired as a graph (project plan, Section 8.2).

    ingest ──> red_flags ──(match)──> emergency
                   │
                   └──> route ──> info      (question about a disease: RAG answer)
                              ├──> ask       (targeted follow-up, at most MAX_FOLLOWUP_TURNS per case)
                              └──> triage    (Stage 3)

* ingest     masks PII, extracts symptoms / onset / severity (rules + optional LLM) and merges structured answers
* red_flags  Stage 1 rules on every new message and on the accumulated symptoms
* ask        asks for missing onset/severity, then for symptoms that separate the likely conditions
* triage     Stage 3 grounded classification
If the `langgraph` package is installed the same nodes run as a LangGraph StateGraph; otherwise a small
built-in runner executes the identical graph.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from pydantic import ValidationError

from app.ai import red_flags, report as report_mod, texts
from app.ai.extract import SYNONYMS, extract
from app.ai.llm import llm
from app.ai.pii import mask
from app.ai.predictor import Predictor
from app.ai.rag import kb
from app.ai.schemas import CaseState, LLMCase, Option, Reply, TriageResult
from app.ai.triage import CATEGORY, summary_text, triage

log = logging.getLogger("aihealth.agent")

MAX_FOLLOWUP_TURNS = int(os.getenv("MAX_FOLLOWUP_TURNS", "2"))
MAX_SYMPTOM_PROMPTS = 3
UNCERTAIN = 0.60  # ask the "do you also have" question when the top condition is below this probability
QUESTION = re.compile(
    r"\?|\b(what|why|how|which|treatment|treat|cure|medicine|medicines|medication|drug|tablet|cause|causes|"
    r"prevent|prevention|precaution|precautions|diet|kya|kyu|kaise|ilaj|ilaaj|dawa|dawai)\b|"
    r"कारण|इलाज|दवा|दवाई|क्या|कैसे|क्यों|बचाव|परहेज़|परहेज|ਕਾਰਨ|ਇਲਾਜ|ਦਵਾਈ|ਕੀ|ਕਿਵੇਂ|ਕਿਉਂ|ਬਚਾਅ|ਪਰਹੇਜ਼", re.I)


@dataclass
class Turn:
    state: CaseState
    predictor: Optional[Predictor]
    text: str = ""
    structured: dict = field(default_factory=dict)
    known_names: list[str] = field(default_factory=list)
    masked: str = ""
    pii_count: int = 0
    new_symptoms: list[str] = field(default_factory=list)
    red: Optional[red_flags.RedFlagResult] = None
    info_disease: Optional[str] = None
    reply: Optional[Reply] = None
    triage: Optional[TriageResult] = None
    path: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------- helpers
def symptom_label(sid: str, lang: str) -> str:
    if lang in ("hi", "pa"):
        lo, hi = ("ऀ", "ॿ") if lang == "hi" else ("਀", "੿")
        for term in SYNONYMS.get(sid, []):
            if term and lo <= term[0] <= hi:
                return term
    text = sid.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def _findings(state: CaseState) -> dict:
    found = state.report_findings
    crit = [f for f in found if str(f.get("status", "")).startswith("critical")]
    abn = [f for f in found if f.get("status") not in ("normal", "negative")]
    order = {"critical_low": 0, "critical_high": 0, "positive": 1, "high": 2, "low": 2}
    dept = sorted(abn, key=lambda f: order.get(f["status"], 3))[0]["department"] if abn else None
    return {"critical": crit, "abnormal": abn, "department": dept}


def _llm_extract(text: str, vocab: list[str], lang: str) -> LLMCase | None:
    if not llm.enabled or len(text.strip()) < 3:
        return None
    system = ("Extract a structured medical case from the patient's message (it may be in English, Hindi, Punjabi "
              "or a mix). Return JSON with keys: chief_complaint (short English phrase or null), symptoms (list of ids "
              "chosen ONLY from the allowed list; include only symptoms the patient says they HAVE), onset_days "
              "(number of days since it started, or null), severity (1-10 or null).")
    user = f"Allowed symptom ids: {', '.join(vocab)}\n\nPatient message: {text}"
    data = llm.json(system, user)
    if not data:
        return None
    try:
        case = LLMCase.model_validate(data)
    except ValidationError:
        return None
    case.symptoms = [s for s in case.symptoms if s in set(vocab)]
    return case


# ---------------------------------------------------------------------------- nodes
def node_ingest(t: Turn) -> Turn:
    t.path.append("ingest")
    s = t.state
    vocab = t.predictor.vocab if t.predictor else list(SYNONYMS)
    if t.text:
        m = mask(t.text, t.known_names)
        t.masked, t.pii_count = m.text, m.total
    ex = extract(t.masked, vocab) if t.masked else None
    new = list(ex.symptoms) if ex else []
    llm_case = _llm_extract(t.masked, vocab, s.language) if t.masked and not t.structured else None
    if llm_case:
        new += [x for x in llm_case.symptoms if x not in new]

    st = t.structured or {}
    picked = [x for x in st.get("symptoms", []) if x in set(vocab)]
    new += [x for x in picked if x not in new]

    # A completed case followed by new symptoms starts a fresh assessment - but a QUESTION that only mentions
    # symptoms already in the case ("what should I do about the itching?") is a follow-up, not a new case.
    followup_question = (s.stage == "complete" and not st and bool(new) and set(new) <= set(s.symptoms)
                         and bool(QUESTION.search(t.masked or "")))
    if s.stage == "complete" and not followup_question and (new or st.get("onset_days") is not None
                                                            or st.get("severity")):
        keep = {"language": s.language, "age_years": s.age_years, "last_condition": s.last_condition}
        s = t.state = CaseState(**keep)

    if st.get("none") and s.offered:
        s.denied = list(dict.fromkeys(s.denied + [x for x in s.offered if x not in picked]))
    elif picked and s.offered:
        s.denied = list(dict.fromkeys(s.denied + [x for x in s.offered if x not in picked]))
    s.offered = []

    t.new_symptoms = [x for x in new if x not in s.symptoms]
    s.symptoms = list(dict.fromkeys(s.symptoms + new))
    s.denied = [x for x in s.denied if x not in s.symptoms]
    if st.get("onset_days") is not None:
        s.onset_days, s.onset_text = float(st["onset_days"]), None
    elif ex and ex.onset_days is not None and s.onset_days is None:
        s.onset_days, s.onset_text = ex.onset_days, ex.onset_text
    elif llm_case and llm_case.onset_days is not None and s.onset_days is None:
        s.onset_days = llm_case.onset_days
    if st.get("severity"):
        s.severity = max(1, min(10, int(st["severity"])))
    elif ex and ex.severity and s.severity is None:
        s.severity = ex.severity
    elif llm_case and llm_case.severity and s.severity is None:
        s.severity = llm_case.severity
    if t.masked:
        s.notes = (s.notes + [t.masked[:500]])[-12:]
        if not s.chief_complaint and new:
            s.chief_complaint = (llm_case.chief_complaint if llm_case and llm_case.chief_complaint
                                 else t.masked[:160])
    return t


def node_red_flags(t: Turn) -> Turn:
    t.path.append("red_flags")
    # While collecting, check the whole case. After a finished case, check only what is NEW in this message:
    # re-checking the old symptoms would turn every follow-up question into a fresh emergency.
    symptoms = t.new_symptoms if t.state.stage == "complete" else t.state.symptoms
    t.red = red_flags.check(t.masked, symptoms)
    return t


def after_red_flags(t: Turn) -> str:
    return "emergency" if t.red and t.red.triggered else "route"


def node_route(t: Turn) -> Turn:
    t.path.append("route")
    s = t.state
    if t.masked and not t.new_symptoms and not t.structured:
        disease = kb.find_disease(t.masked)
        if disease and (QUESTION.search(t.masked) or not s.symptoms or s.stage == "complete"):
            t.info_disease = disease
        elif s.stage == "complete" and QUESTION.search(t.masked) and s.last_condition:
            t.info_disease = s.last_condition
    return t


def after_route(t: Turn) -> str:
    s = t.state
    if t.info_disease:
        return "info"
    if s.stage == "complete":
        return "info"  # no new case and not a recognised question: gentle prompt
    if not s.symptoms:
        return "ask" if s.prompts < MAX_SYMPTOM_PROMPTS else "triage"
    if s.followup_turns >= MAX_FOLLOWUP_TURNS:
        return "triage"
    if (s.onset_days is None or s.severity is None) and "onset_severity" not in s.asked:
        return "ask"
    if "more_symptoms" not in s.asked and t.predictor:
        cands = t.predictor.predict(s.symptoms)
        if cands and cands[0]["probability"] < UNCERTAIN and len(cands) > 1:
            extra = t.predictor.discriminating_symptoms([c["disease"] for c in cands],
                                                        set(s.symptoms) | set(s.denied))
            if extra:
                return "ask"
    return "triage"


def node_ask(t: Turn) -> Turn:
    t.path.append("ask")
    s, lang = t.state, t.state.language
    if not s.symptoms:
        s.prompts += 1
        key = "greet_ask" if s.prompts == 1 else "no_symptoms"
        t.reply = Reply(kind="question", text=texts.t(lang, key), input="symptoms")
        return t
    s.followup_turns += 1
    if (s.onset_days is None or s.severity is None) and "onset_severity" not in s.asked:
        s.asked.append("onset_severity")
        opts = []
        if s.onset_days is None:
            opts += [Option(value=f"onset:{v}", label=lbl) for v, lbl in texts.t(lang, "onset_options")]
        if s.severity is None:
            opts += [Option(value=f"severity:{v}", label=lbl) for v, lbl in texts.t(lang, "severity_options")]
        names = ", ".join(symptom_label(x, lang) for x in s.symptoms)
        if s.onset_days is None and s.severity is None:
            text = texts.t(lang, "ask_onset_severity", symptoms=names)
        else:
            text = texts.t(lang, "ask_onset" if s.onset_days is None else "ask_severity")
        t.reply = Reply(kind="question", text=text, options=opts, input="onset_severity")
        return t
    s.asked.append("more_symptoms")
    cands = t.predictor.predict(s.symptoms)
    extra = t.predictor.discriminating_symptoms([c["disease"] for c in cands], set(s.symptoms) | set(s.denied))
    s.offered = extra
    opts = [Option(value=f"sym:{x}", label=symptom_label(x, lang)) for x in extra]
    opts.append(Option(value="none", label=texts.t(lang, "none_of_these")))
    t.reply = Reply(kind="question", text=texts.t(lang, "ask_more"), options=opts, multi=True, input="pick_symptoms")
    return t


def node_triage(t: Turn) -> Turn:
    t.path.append("triage")
    s, lang = t.state, t.state.language
    result = triage(s, t.predictor, _findings(s))
    s.stage = "complete"
    if result.conditions and not result.low_confidence:
        s.last_condition = result.conditions[0].disease
    t.triage = result
    s.last_result = _summary(result)
    kind = "emergency" if result.emergency else "result"
    text = summary_text(result, lang)
    if result.emergency:
        reason = result.rationale[-1] if result.rationale else ""
        text = texts.t(lang, "emergency", reason=reason) + "\n\n" + text
    t.reply = Reply(kind=kind, text=text, triage=result, sources=result.sources, stage="complete")
    return t


def node_emergency(t: Turn) -> Turn:
    t.path.append("emergency")
    s, lang = t.state, t.state.language
    red = t.red
    top = red.matches[0]
    fa = next((kb.first_aid_for(m.first_aid) for m in red.matches if m.first_aid), None)
    result = TriageResult(
        esi_level=red.level, category=CATEGORY[red.level], department_code=red.department,
        rationale=[f"Red-flag rule: {m.label} (matched: “{m.evidence}”)" for m in red.matches],
        emergency=True, trigger_source="rule_engine", red_flags=[m.__dict__ for m in red.matches],
        first_aid=fa, model_version=t.predictor.version if t.predictor else "",
        precautions=["Call 108 (ambulance) or 112 now", "Do not drive yourself", "Stay with someone"])
    s.stage = "complete"
    t.triage = result
    s.last_result = _summary(result)
    text = texts.t(lang, "emergency", reason=top.label)
    if any(m.rule_id == "self_harm" for m in red.matches):
        text = texts.t(lang, "self_harm") + "\n\n" + text
    t.reply = Reply(kind="emergency", text=text, triage=result, stage="complete")
    return t


def node_info(t: Turn) -> Turn:
    t.path.append("info")
    lang = t.state.language
    if not t.info_disease:
        answer = _followup_answer(t) if t.state.stage == "complete" else None
        if answer:
            t.reply = Reply(kind="info", text=answer["text"], sources=answer["sources"], stage=t.state.stage)
            return t
        last = t.state.last_result or {}
        key = ("after_emergency" if last.get("emergency") else "after_result") if t.state.stage == "complete" \
            else "info_unknown"
        t.reply = Reply(kind="message", text=texts.t(lang, key), stage=t.state.stage)
        return t
    info = kb.disease_info(t.info_disease)
    passages = kb.retrieve(f"{t.info_disease} {t.masked}", k=3, kind="disease", disease=t.info_disease)
    sources = [{"id": p["id"], "title": p["title"], "source": p["source"]} for p in passages]
    answer = None
    if llm.enabled:
        lang_name = {"en": "English", "hi": "Hindi", "pa": "Punjabi"}[lang]
        data = llm.json(
            "Answer the patient's health question using ONLY the evidence passages. Never give medicine doses or "
            "prescribe; say a doctor decides treatment. Return JSON {\"answer\": string} written in "
            f"{lang_name}, at most 150 words.",
            f"Question: {t.masked}\n\nEvidence:\n" + "\n".join(f"[{p['id']}] {p['text']}" for p in passages))
        if data and isinstance(data.get("answer"), str) and 0 < len(data["answer"]) < 3000:
            answer = data["answer"]
    t.reply = Reply(kind="info", text=answer or texts.t(lang, "info_intro", disease=t.info_disease),
                    info={**info, "llm_answer": bool(answer)}, sources=sources, stage=t.state.stage)
    return t


def _summary(result: TriageResult) -> dict:
    """What a follow-up question may refer to: the last result, kept short."""
    return {"esi_level": result.esi_level, "category": result.category, "department": result.department_code,
            "emergency": result.emergency, "conditions": [c.disease for c in result.conditions[:3]],
            "precautions": list(result.precautions[:6]), "reasons": list(result.rationale[:4])}


def _followup_answer(t: Turn) -> dict | None:
    """Free-form follow-up about the last result ("is this enough?", "what should I eat?").

    Only with an LLM; grounded in the last result and the knowledge base. The answer may never lower the urgency,
    give doses or prescribe. Returns None (caller shows the fixed hint) when the LLM is off or fails.
    """
    s = t.state
    if not llm.enabled or not s.last_result or not t.masked.strip():
        return None
    last = s.last_result
    query = f"{t.masked} {' '.join(last.get('conditions', []))}"
    passages = kb.retrieve(query, k=4, kind="disease", disease=s.last_condition) if s.last_condition \
        else kb.retrieve(query, k=4)
    lang_name = {"en": "English", "hi": "Hindi", "pa": "Punjabi"}[s.language]
    system = (
        "You are the follow-up helper of a hospital triage assistant. The patient already received the result "
        "below and is asking a follow-up question. Answer using ONLY the result and the evidence passages. Rules: "
        "never lower or question the urgency level; if the result is an emergency or ESI 1-2, tell them to call 108 "
        "or go to the emergency department now; never give medicine names with doses and never prescribe; say a "
        "doctor decides treatment; if they report new or worse symptoms, tell them to describe them so a new check "
        "starts; if the question is unrelated to health, say you can only help with this health check. "
        f"Write in {lang_name}, warm and simple, at most 120 words. Return JSON {{\"answer\": string}}.")
    user = (f"Patient's question: {t.masked}\n\nLast result: urgency ESI {last.get('esi_level')} "
            f"({last.get('category')}), department {last.get('department')}, emergency={last.get('emergency')}, "
            f"possible conditions: {', '.join(last.get('conditions', [])) or 'unclear'}; precautions: "
            f"{'; '.join(last.get('precautions', []))}; reasons: {'; '.join(last.get('reasons', []))}\n\nEvidence:\n"
            + "\n".join(f"[{p['id']}] {p['text']}" for p in passages))
    data = llm.json(system, user)
    answer = data.get("answer") if data else None
    if not isinstance(answer, str) or not 0 < len(answer.strip()) < 3000:
        return None
    return {"text": answer.strip(), "sources": [{"id": p["id"], "title": p["title"], "source": p["source"]}
                                                 for p in passages]}


NODES: dict[str, Callable[[Turn], Turn]] = {
    "ingest": node_ingest, "red_flags": node_red_flags, "route": node_route, "ask": node_ask,
    "triage": node_triage, "emergency": node_emergency, "info": node_info,
}
EDGES: dict[str, str | Callable[[Turn], str]] = {
    "ingest": "red_flags", "red_flags": after_red_flags, "route": after_route,
}
TERMINAL = {"ask", "triage", "emergency", "info"}


# ---------------------------------------------------------------------------- graph runners
def _run_builtin(t: Turn) -> Turn:
    node = "ingest"
    for _ in range(10):
        t = NODES[node](t)
        if node in TERMINAL:
            return t
        nxt = EDGES[node]
        node = nxt(t) if callable(nxt) else nxt
    raise RuntimeError("graph did not terminate")


_LANGGRAPH = None


def _langgraph():
    global _LANGGRAPH
    if _LANGGRAPH is None:
        try:
            from typing import Any, TypedDict

            from langgraph.graph import END, StateGraph

            class GState(TypedDict):
                turn: Any

            g = StateGraph(GState)
            for name, fn in NODES.items():
                g.add_node(name, lambda st, fn=fn: {"turn": fn(st["turn"])})
            g.set_entry_point("ingest")
            g.add_edge("ingest", "red_flags")
            g.add_conditional_edges("red_flags", lambda st: after_red_flags(st["turn"]),
                                    {"emergency": "emergency", "route": "route"})
            g.add_conditional_edges("route", lambda st: after_route(st["turn"]),
                                    {"info": "info", "ask": "ask", "triage": "triage"})
            for name in TERMINAL:
                g.add_edge(name, END)
            _LANGGRAPH = g.compile()
            log.info("Assistant graph running on LangGraph")
        except Exception as exc:  # not installed or incompatible version
            log.info("LangGraph not available (%s); using the built-in graph runner", exc.__class__.__name__)
            _LANGGRAPH = False
    return _LANGGRAPH or None


def engine_name() -> str:
    return "langgraph" if _langgraph() else "builtin"


def run_turn(state: CaseState, predictor: Optional[Predictor], text: str = "", structured: dict | None = None,
             known_names: list[str] | None = None) -> Turn:
    snapshot = state.model_dump()
    t = Turn(state=state, predictor=predictor, text=text or "", structured=structured or {},
             known_names=known_names or [])
    graph = _langgraph()
    if graph is not None:
        try:
            return graph.invoke({"turn": t})["turn"]
        except Exception as exc:
            log.warning("LangGraph run failed (%s); retrying with built-in runner", exc)
            t = Turn(state=CaseState(**snapshot), predictor=predictor, text=text or "",
                     structured=structured or {}, known_names=known_names or [])
    try:
        return _run_builtin(t)
    except Exception as exc:  # last line of defence: never return a routine answer on failure
        log.exception("assistant turn failed: %s", exc)
        t = Turn(state=CaseState(**snapshot), predictor=predictor)
        from app.ai.triage import safe_fallback
        t.triage = safe_fallback(t.state, predictor)
        t.state.stage = "complete"
        t.reply = Reply(kind="result", text=texts.t(t.state.language, "fallback"), triage=t.triage, stage="complete")
        t.path.append("fallback")
        return t


# ---------------------------------------------------------------------------- reports
def handle_report(state: CaseState, predictor: Optional[Predictor], text: str, kind: str, method: str,
                  warnings: list[str], known_names: list[str] | None = None) -> tuple[Turn, dict]:
    """A report was uploaded and its text extracted. Mask it, read lab values, check red flags."""
    lang = state.language
    m = mask(text, known_names)
    masked = m.text
    findings = report_mod.analyse(masked)
    fdicts = [f.to_dict() for f in findings]
    if state.stage == "complete":
        state = CaseState(language=state.language, age_years=state.age_years, last_condition=state.last_condition)
    state.report_findings = (state.report_findings + fdicts)[-30:]
    state.report_text = masked[:4000]

    summary = None
    if llm.enabled and masked.strip():
        lang_name = {"en": "English", "hi": "Hindi", "pa": "Punjabi"}[lang]
        data = llm.json("Explain this medical report to the patient in simple words. Do not diagnose or prescribe. "
                        f"Return JSON {{\"summary\": string}} in {lang_name}, at most 120 words.", masked[:6000])
        if data and isinstance(data.get("summary"), str):
            summary = data["summary"][:2000]

    payload = {"kind": kind, "method": method, "warnings": warnings, "pii_masked": m.total,
               "masked_text": masked[:6000], "findings": fdicts, "summary": summary,
               "suggested_department": report_mod.suggested_department(findings)}
    kind_label = {"txt": "text file", "pdf": "PDF report", "jpeg": "report photo"}.get(kind, kind)
    abn = report_mod.abnormal(findings)
    if not masked.strip():
        msg = texts.t(lang, "report_empty")
    elif not findings:
        msg = texts.t(lang, "report_none")
    else:
        flagged = texts.t(lang, "report_flagged", items=", ".join(
            f"{f.test} {f.value}{(' ' + f.unit) if f.unit else ''} ({f.status.replace('_', ' ')})" for f in abn)) \
            if abn else texts.t(lang, "report_ok")
        msg = texts.t(lang, "report_read", kind=kind_label, n=len(findings), flagged=flagged)

    # Doctor's notes / prescriptions: take the patient's complaints ("c/o fever x 3 days") into the case.
    complaint_lines = [ln for ln in masked.splitlines()
                       if re.search(r"(?i)\b(c/o|c\.o\.|complain|complaints?|presenting|chief complaint|symptoms?|"
                                    r"h/o|history of present)", ln)]
    noted: list[str] = []
    if complaint_lines and predictor:
        cl = "\n".join(complaint_lines)
        # include the line right after each complaint line (complaints often continue on the next line)
        lines = masked.splitlines()
        extra = [lines[i + 1] for i, ln in enumerate(lines[:-1]) if ln in complaint_lines]
        ex = extract(cl + "\n" + "\n".join(extra), predictor.vocab)
        noted = [x for x in ex.symptoms if x not in state.symptoms]
        state.symptoms = list(dict.fromkeys(state.symptoms + ex.symptoms))
        if ex.onset_days is not None and state.onset_days is None:
            state.onset_days, state.onset_text = ex.onset_days, ex.onset_text
        if noted and not state.chief_complaint:
            state.chief_complaint = ("From uploaded note: " + ", ".join(x.replace("_", " ") for x in noted))[:160]
    payload["complaints_found"] = noted

    t = Turn(state=state, predictor=predictor, masked=masked)
    t.red = red_flags.check(masked, state.symptoms)
    if t.red.triggered:
        t = node_emergency(t)
        t.reply.text = msg + "\n\n" + t.reply.text
    elif report_mod.critical(findings):
        t = node_triage(t)
        t.reply.text = msg + "\n\n" + t.reply.text
    elif noted:
        # Continue the normal follow-up flow (onset / severity / more symptoms) using the complaints found.
        nxt = after_route(t)
        t = NODES[nxt](t)
        t.reply.text = msg + "\n\n" + texts.t(lang, "report_complaints", items=", ".join(
            symptom_label(x, lang) for x in noted)) + "\n\n" + t.reply.text
    else:
        t.reply = Reply(kind="report", text=msg + "\n\n" + texts.t(lang, "report_next"), input="symptoms")
    t.reply.report = payload
    t.path.append("report")
    return t, payload
