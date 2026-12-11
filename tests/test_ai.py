"""Tests for the Module 02/03 AI layer (no web server needed):  python -m pytest -q tests/test_ai.py"""
import pytest

from app.ai import files, pii, red_flags, report
from app.ai.agent import run_turn
from app.ai.extract import extract
from app.ai.predictor import from_disk
from app.ai.rag import kb
from app.ai.schemas import CaseState
from app.ai.triage import rule_esi, triage


@pytest.fixture(scope="module")
def predictor():
    return from_disk()


# ------------------------------------------------------------------ Stage 1: red flags
@pytest.mark.parametrize("rule", red_flags.RULES, ids=lambda r: r.id)
def test_every_red_flag_rule_triggers(rule):
    """Plan 10.3: every defined emergency pattern must trigger the SOS flow."""
    text = " and ".join(group[0] for group in rule.groups)
    result = red_flags.check(text)
    assert result.triggered, f"{rule.id} did not trigger on: {text}"
    assert result.level <= 2


@pytest.mark.parametrize("text", [
    "I have chest pain and breathlessness",
    "my father is unconscious",
    "मेरे पिता को लकवा मार गया है",
    "ਮੇਰੀ ਮਾਂ ਬੇਹੋਸ਼ ਹੈ",
    "she is vomiting blood since morning",
    "he can't breathe",
    "no fever but chest pain",            # negation of fever must not hide the chest pain
])
def test_red_flag_examples(text):
    assert red_flags.check(text).triggered


@pytest.mark.parametrize("text", ["no chest pain, only itching", "mild headache since yesterday",
                                  "I had food poisoning last week", "सीने में दर्द नहीं है, बस खांसी"])
def test_red_flags_not_triggered(text):
    assert not red_flags.check(text).triggered


def test_red_flag_from_symptom_ids():
    assert red_flags.check("", ["chest_pain", "breathlessness"]).level == 2
    assert red_flags.check("", ["coma"]).level == 1


# ------------------------------------------------------------------ PII masking
def test_pii_masking():
    text = ("Patient Name: Ravi Kumar Sharma\nUHID: AB12345\nMobile 98765 43210, email ravi@example.com\n"
            "Aadhaar 2345 6789 0123, PAN ABCDE1234F\nRef by Dr. Neha Bansal\nHaemoglobin 9.1 g/dL")
    out = pii.mask(text, known_names=["Ravi Kumar Sharma"]).text
    for secret in ["Ravi", "AB12345", "98765", "ravi@example.com", "2345 6789", "ABCDE1234F", "Neha"]:
        assert secret not in out, secret
    assert "9.1" in out  # lab values survive


def test_pii_keeps_lab_numbers():
    out = pii.mask("Platelet count 145000 /cumm, TLC 11500").text
    assert "145000" in out and "11500" in out


# ------------------------------------------------------------------ file validation
def make_pdf(lines):
    """Builds a small valid one-page PDF with a text layer (no extra libraries needed)."""
    ops = " ".join(f"({ln}) Tj 0 -20 Td" for ln in lines)
    stream = f"BT /F1 12 Tf 20 170 Td {ops} ET".encode()
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
            b"<</Length " + str(len(stream)).encode() + b">>stream\n" + stream + b"\nendstream",
            b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj".encode() + body + b"endobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer<</Size {len(objs) + 1}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF".encode()
    return bytes(out)


MIN_PDF = make_pdf(["Haemoglobin 8.9 g/dL", "Platelet count 45000"])


def test_txt_accepted():
    out = files.extract("notes.txt", "Fever since 2 days\x07, headache".encode())
    assert out.kind == "txt" and "\x07" not in out.text


def test_pdf_text_extracted():
    out = files.extract("report.pdf", MIN_PDF)
    assert out.method == "pdf-text" and "Haemoglobin" in out.text


def test_renamed_file_rejected():
    with pytest.raises(files.FileRejected, match="does not match"):
        files.validate("photo.jpg", MIN_PDF)


def test_unsupported_and_oversized_rejected():
    with pytest.raises(files.FileRejected):
        files.validate("x.png", b"\x89PNG\r\n\x1a\n....")
    with pytest.raises(files.FileRejected):
        files.validate("x.exe", b"MZ\x90\x00")
    with pytest.raises(files.FileRejected, match="5 MB"):
        files.validate("big.txt", b"a" * (5 * 1024 * 1024 + 1))
    with pytest.raises(files.FileRejected):
        files.validate("bin.txt", b"\x00\x01\x02binary")


def test_jpeg_ocr():
    if not files.tesseract_available():
        pytest.skip("Tesseract not installed")
    import cv2
    import numpy as np
    img = np.full((200, 900, 3), 255, np.uint8)
    cv2.putText(img, "Haemoglobin 9.5 g/dL", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
    ok, buf = cv2.imencode(".jpg", img)
    out = files.extract("lab.jpg", buf.tobytes())
    assert out.method == "ocr-tesseract" and "9.5" in out.text


# ------------------------------------------------------------------ report reading
def test_report_findings():
    found = {f.key: f for f in report.analyse(files.extract("r.pdf", MIN_PDF).text)}
    assert found["hb"].status == "low"
    assert found["platelets"].status == "low" and found["platelets"].value == 45000
    text = "HbA1c 7.2 %\nDengue NS1 Antigen: Positive\nMalaria parasite: Not detected\nPlatelets 15000"
    found = {f.key: f for f in report.analyse(text)}
    assert found["hba1c"].status == "high" and "hb" not in found
    assert found["dengue"].status == "positive" and found["malaria"].status == "negative"
    assert found["platelets"].status == "critical_low"


# ------------------------------------------------------------------ extraction
def test_extract_english_hindi_punjabi(predictor):
    v = predictor.vocab
    e = extract("I have fever and vomiting since 3 days, pain is 7/10", v)
    assert {"high_fever", "vomiting"} <= set(e.symptoms) and e.onset_days == 3 and e.severity == 7
    assert {"high_fever", "headache"} <= set(extract("मुझे 2 दिन से बुखार और सिरदर्द है", v).symptoms)
    assert {"high_fever", "cough"} <= set(extract("ਮੈਨੂੰ ਬੁਖਾਰ ਅਤੇ ਖੰਘ ਹੈ", v).symptoms)
    assert "chest_pain" not in extract("no chest pain, only cough", v).symptoms


# ------------------------------------------------------------------ RAG
def test_retrieval_and_disease_lookup():
    assert kb.find_disease("what is the treatment for dengue?") == "Dengue"
    assert kb.find_disease("टाइफाइड का इलाज क्या है") == "Typhoid"
    hits = kb.retrieve("dengue platelets fluids paracetamol", k=3, kind="disease")
    assert hits and hits[0]["id"].startswith("dengue")
    assert kb.retrieve("chest pain stroke high risk", k=1, kind="esi")[0]["kind"] == "esi"
    info = kb.disease_info("Malaria")
    assert info["medicines"] and info["precautions"]


# ------------------------------------------------------------------ Stage 3 safety
def test_triage_never_routine_on_failure(predictor):
    class Broken:
        version = "x"

        def predict(self, _):
            raise RuntimeError("boom")
    res = triage(CaseState(symptoms=["cough"]), Broken())
    assert res.fallback and res.esi_level <= 3


def test_dangerous_candidate_escalates():
    level, _, _ = rule_esi(CaseState(symptoms=["x"], severity=3, onset_days=1),
                           [{"disease": "GERD", "probability": 0.6, "department_code": "GASTRO", "urgency_hint": 4},
                            {"disease": "Heart attack", "probability": 0.3, "department_code": "CARDIO",
                             "urgency_hint": 1}], [], [])
    assert level == 2


def test_critical_lab_value_escalates():
    level, _, _ = rule_esi(CaseState(severity=2, onset_days=1), [], [{"test": "Platelet count"}], [])
    assert level == 2


# ------------------------------------------------------------------ Stage 2 agent
def test_agent_follow_up_then_result(predictor):
    st = CaseState()
    t = run_turn(st, predictor, "I have itching and skin rash")
    assert t.reply.kind == "question" and t.reply.input == "onset_severity"
    t = run_turn(t.state, predictor, structured={"onset_days": 7, "severity": 3})
    turns = 1
    while t.reply.kind == "question":
        t = run_turn(t.state, predictor, structured={"none": True})
        turns += 1
    assert turns <= 2  # follow-up limit
    assert t.reply.kind == "result" and t.reply.triage.department_code == "DERM"


def test_agent_emergency_bypasses_ml(predictor):
    t = run_turn(CaseState(), predictor, "my mother has face drooping and slurred speech")
    assert t.reply.kind == "emergency" and t.triage.trigger_source == "rule_engine"
    assert "triage" not in t.path


def test_agent_masks_pii_before_storage(predictor):
    t = run_turn(CaseState(), predictor, "I am Aman Preet, 9876543210, fever since 2 days",
                 known_names=["Aman Preet"])
    joined = " ".join(t.state.notes)
    assert "Aman" not in joined and "9876543210" not in joined


def test_agent_answers_disease_question(predictor):
    t = run_turn(CaseState(), predictor, "What medicines are used for typhoid?")
    assert t.reply.kind == "info" and t.reply.info["name"] == "Typhoid" and t.reply.sources


def test_report_cells_on_separate_lines_and_reference_words():
    text = "Haemoglobin\n9.2\ng/dL\n12-17\nPlatelet count\n45000\nDengue NS1 Antigen   Positive   Negative\nVitamin 0 14 ng/mL"
    found = {f.key: f for f in report.analyse(text)}
    assert found["hb"].value == 9.2 and found["platelets"].value == 45000
    assert found["dengue"].status == "positive"      # "Negative" is only the printed reference
    assert found["vitd"].status == "low"             # OCR often reads "D" as "0"


def test_doctor_note_complaints_start_follow_up(predictor):
    from app.ai.agent import handle_report
    note = "Name: Test\nc/o fever with chills x 3 days\nheadache, vomiting\nAdv: CBC"
    t, payload = handle_report(CaseState(), predictor, note, "txt", "text", [], [])
    assert {"high_fever", "chills"} <= set(payload["complaints_found"])
    assert t.state.onset_days == 3 and t.reply.kind == "question"


# ------------------------------------------------------------------ follow-up questions after a result
def _finish_case(predictor):
    t = run_turn(CaseState(), predictor, "I have itching and skin rash")
    t = run_turn(t.state, predictor, structured={"onset_days": 7, "severity": 3})
    for _ in range(2):
        if t.reply.kind in ("result", "emergency"):
            break
        t = run_turn(t.state, predictor, structured={"none": True})
    return t


def test_followup_without_llm_shows_hint(predictor):
    t = _finish_case(predictor)
    assert t.state.last_result and t.reply.kind == "result"
    r = run_turn(t.state, predictor, "is this enough")
    assert r.reply.kind == "message"


def test_followup_with_llm_is_answered_and_grounded(predictor, monkeypatch):
    from app.ai import agent as agent_mod
    t = _finish_case(predictor)
    seen = {}

    def fake_json(system, user, image=None, mime="image/jpeg"):
        if "follow-up helper" in system:
            seen["user"] = user
            return {"answer": "Keep the skin clean and see a Dermatology doctor in a few days."}
        return None  # symptom extraction: nothing new
    monkeypatch.setattr(type(agent_mod.llm), "enabled", property(lambda self: True))
    monkeypatch.setattr(agent_mod.llm, "json", fake_json)
    r = run_turn(t.state, predictor, "is this enough")
    assert r.reply.kind == "info" and "Dermatology" in r.reply.text
    assert r.reply.sources, "answer must come with knowledge-base sources"
    assert "Last result: urgency ESI" in seen["user"]


# ------------------------------------------------------------------ review fixes (Dec 2026)
@pytest.mark.parametrize("text", ["I don't have fever", "I dont have cough", "she doesn't have a rash",
                                  "I haven't vomited", "I didn't vomit", "I don't have any fever"])
def test_contraction_negation_is_respected(predictor, text):
    assert extract(text, predictor.vocab).symptoms == []


def test_negation_does_not_cross_but(predictor):
    assert extract("I don't have fever but I have cough", predictor.vocab).symptoms == ["cough"]
    assert red_flags.check("I don't have fever but I have chest pain and sweating").triggered


@pytest.mark.parametrize("text", ["I feel like killing myself", "mujhe marne ka mann karta hai",
                                  "main jeena nahi chahta", "I don't want to live anymore"])
def test_self_harm_phrasings(text):
    r = red_flags.check(text)
    assert r.triggered and r.matches[0].rule_id == "self_harm"


def test_not_wanting_to_die_is_not_self_harm():
    assert not red_flags.check("I don't want to die, I just have a bad cold").triggered


def test_chest_pressure_with_jaw_pain_and_infant_fever_hindi():
    assert red_flags.check("pressure in my chest and pain in my jaw").matches[0].rule_id == "chest_pain_cardiac"
    assert red_flags.check("बच्चे को तेज बुखार है, 2 महीने का है").triggered


def test_followup_question_about_same_symptom_does_not_restart(predictor):
    t = _finish_case(predictor)
    r = run_turn(t.state, predictor, "what should I do about the itching?")
    assert r.reply.kind == "info" and r.state.stage == "complete"


def test_followup_after_emergency_is_not_a_new_emergency(predictor):
    e = run_turn(CaseState(), predictor, "my father has chest pain and is sweating a lot")
    assert e.reply.kind == "emergency"
    r = run_turn(e.state, predictor, "which hospital is nearest?")
    assert r.reply.kind == "message" and "108" in r.reply.text
    r2 = run_turn(e.state, predictor, "he fainted and is not waking up")
    assert r2.reply.kind == "emergency"


def test_hinglish_onset_words(predictor):
    assert extract("itching kal se", predictor.vocab).onset_days == 1
    assert extract("parso se ulti ho rahi hai", predictor.vocab).onset_days == 2
