"""Module 02: AI assistant, report upload and patient history."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.ai import agent, files
from app.ai.llm import llm
from app.ai.predictor import from_model_service
from app.ai.schemas import CaseState, Lang
from app.database import get_db
from app.ml_service import model_service
from app.models import (AuditLog, Conversation, Department, Doctor, EmergencyEvent, Message, Patient, PatientHistory,
                        UploadedDocument, utcnow)
from app.routers.doctors import clinic_now, dept_counts, to_out
from app.security import current_patient

router = APIRouter(prefix="/api", tags=["AI assistant & history"])
_PRED = {"bundle": None, "predictor": None}


def predictor():
    if _PRED["bundle"] is not model_service.bundle:
        _PRED["bundle"], _PRED["predictor"] = model_service.bundle, from_model_service(model_service)
    return _PRED["predictor"]


# ---------------------------------------------------------------- schemas
class MessageIn(BaseModel):
    conversation_id: Optional[str] = None
    text: str = Field(min_length=1, max_length=2000)
    language: Optional[Lang] = None


class FollowUpIn(BaseModel):
    conversation_id: str
    text: Optional[str] = Field(default=None, max_length=2000)
    display: Optional[str] = Field(default=None, max_length=300, description="What to show as the user's reply")
    symptoms: list[str] = Field(default_factory=list, max_length=20)
    onset_days: Optional[float] = Field(default=None, ge=0, le=3650)
    severity: Optional[int] = Field(default=None, ge=1, le=10)
    none: bool = False
    language: Optional[Lang] = None


# ---------------------------------------------------------------- helpers
def _age(patient: Patient) -> Optional[int]:
    if not patient.date_of_birth:
        return None
    today = date.today()
    dob = patient.date_of_birth
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))


def _conversation(db: Session, patient: Patient, conversation_id: Optional[str], lang: str) -> Conversation:
    if conversation_id:
        conv = db.get(Conversation, conversation_id)
        if conv is None or conv.patient_id != patient.id:
            raise HTTPException(404, "Conversation not found")
        return conv
    conv = Conversation(patient_id=patient.id, language=lang,
                        state_json=CaseState(language=lang, age_years=_age(patient)).model_dump_json())
    db.add(conv)
    db.flush()
    return conv


def _state(conv: Conversation, patient: Patient, lang: str) -> CaseState:
    try:
        state = CaseState.model_validate_json(conv.state_json or "{}")
    except Exception:
        state = CaseState()
    state.language = lang
    state.age_years = _age(patient)
    return state


def _doctors(db: Session, dept: str) -> list[dict]:
    docs = db.scalars(select(Doctor).options(selectinload(Doctor.slots), selectinload(Doctor.department))
                      .join(Department).where(Department.code == dept)).unique().all()
    counts = dept_counts(db)
    today = clinic_now().weekday()
    out = [to_out(d, today, counts).model_dump() for d in docs if not d.on_leave]
    out.sort(key=lambda d: (not d["available_now"], not d["available_on_selected_day"], -d["experience_years"]))
    return out[:3]


def _finish_turn(db: Session, patient: Patient, conv: Conversation, turn, user_text: Optional[str]) -> dict:
    reply = turn.reply
    if user_text:
        db.add(Message(conversation_id=conv.id, role="user", content=user_text[:2000]))
    tri = reply.triage
    finished = tri is not None and reply.stage == "complete" and reply.kind in ("result", "emergency")
    if finished:
        reply.doctors = _doctors(db, tri.department_code)
        s = turn.state
        symptoms = ",".join(s.symptoms)
        # A follow-up that repeats the same result (e.g. the emergency warning again) is not a new assessment.
        last = db.scalar(select(PatientHistory).where(PatientHistory.conversation_id == conv.id)
                         .order_by(PatientHistory.created_at.desc()).limit(1))
        repeated = last is not None and (last.triage_level, last.department_code, last.symptoms,
                                         last.trigger_source) == (tri.esi_level, tri.department_code, symptoms,
                                                                  tri.trigger_source)
        if not repeated:
            db.add(PatientHistory(
                patient_id=patient.id, conversation_id=conv.id, chief_complaint=(s.chief_complaint or "")[:200],
                symptoms=symptoms, department_code=tri.department_code, risk_category=tri.category,
                triage_level=tri.esi_level, top_condition=(tri.conditions[0].disease if tri.conditions and
                                                          not tri.low_confidence else ""),
                trigger_source=tri.trigger_source, model_version=tri.model_version, llm_model=tri.llm_model))
        conv.model_version = tri.model_version
        conv.status = "emergency" if tri.emergency else "completed"
        if tri.emergency:
            # One open emergency per conversation: a repeated warning re-uses it instead of opening another.
            open_event = db.scalar(select(EmergencyEvent).where(EmergencyEvent.conversation_id == conv.id,
                                                                EmergencyEvent.status == "active")
                                   .order_by(EmergencyEvent.created_at.desc()).limit(1))
            if open_event is not None:
                reply.emergency_event_id = open_event.id
            else:
                event = EmergencyEvent(patient_id=patient.id, conversation_id=conv.id, risk_level=tri.esi_level,
                                       trigger_source=tri.trigger_source,
                                       reason=(tri.red_flags[0]["label"] if tri.red_flags else tri.rationale[-1])[:200])
                db.add(event)
                db.flush()
                reply.emergency_event_id = event.id
                db.add(AuditLog(actor=patient.id, action="emergency.detected", reference=event.id))
    elif reply.stage == "collecting":
        conv.status = "active"
    if not conv.title:
        basis = turn.state.chief_complaint or user_text or "Report upload"
        conv.title = re.sub(r"\s+", " ", basis)[:120]
    conv.state_json = turn.state.model_dump_json()
    conv.updated_at = utcnow()
    msg = Message(conversation_id=conv.id, role="assistant", content=reply.text,
                  payload_json=reply.model_dump_json())
    db.add(msg)
    db.commit()
    return {"conversation_id": conv.id, "reply": reply.model_dump(), "engine": agent.engine_name(),
            "path": turn.path}


# ---------------------------------------------------------------- endpoints
@router.post("/assistant/message", summary="Send symptoms or a question to the AI assistant")
def assistant_message(body: MessageIn, patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    lang = body.language or patient.language
    conv = _conversation(db, patient, body.conversation_id, lang)
    state = _state(conv, patient, lang)
    turn = agent.run_turn(state, predictor(), text=body.text, known_names=[patient.name])
    return _finish_turn(db, patient, conv, turn, turn.masked or body.text)


@router.post("/assistant/follow-up", summary="Answer the assistant's follow-up question")
def assistant_follow_up(body: FollowUpIn, patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    lang = body.language or patient.language
    conv = _conversation(db, patient, body.conversation_id, lang)
    state = _state(conv, patient, lang)
    structured = {k: v for k, v in {"symptoms": body.symptoms, "onset_days": body.onset_days,
                                    "severity": body.severity, "none": body.none}.items() if v}
    if body.onset_days == 0:
        structured["onset_days"] = 0.0
    turn = agent.run_turn(state, predictor(), text="" if structured else (body.text or ""),
                          structured=structured, known_names=[patient.name])
    shown = body.display or turn.masked or body.text or ""
    return _finish_turn(db, patient, conv, turn, shown)


@router.post("/assistant/upload", summary="Upload a TXT, PDF or JPEG report for reading (max 5 MB)")
async def assistant_upload(file: UploadFile = File(...), conversation_id: Optional[str] = Form(None),
                           language: Optional[str] = Form(None),
                           patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    data = await file.read(files.MAX_BYTES + 1)
    name = re.sub(r"[^\w.\- ]", "_", file.filename or "upload")[:120]
    lang = language if language in ("en", "hi", "pa") else patient.language
    try:
        kind = files.validate(name, data)
    except files.FileRejected as exc:
        db.add(AuditLog(actor=patient.id, action="upload.rejected", reference=name[:80]))
        db.commit()
        raise HTTPException(422, str(exc))
    conv = _conversation(db, patient, conversation_id, lang)
    state = _state(conv, patient, lang)
    from starlette.concurrency import run_in_threadpool
    try:
        extracted = await run_in_threadpool(files.extract, name, data, llm.vision_ocr if llm.enabled else None)
    except files.FileRejected as exc:
        raise HTTPException(422, str(exc))
    turn, payload = await run_in_threadpool(agent.handle_report, state, predictor(), extracted.text, kind,
                                            extracted.method, extracted.warnings, [patient.name])
    doc = UploadedDocument(patient_id=patient.id, conversation_id=conv.id, file_type=kind, original_name=name,
                           size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                           processing_status="processed" if extracted.text else "empty",
                           extraction_method=extracted.method, pii_masked=payload["pii_masked"],
                           masked_text=payload["masked_text"])
    db.add(doc)
    db.flush()
    db.add(AuditLog(actor=patient.id, action="upload.processed", reference=doc.id))
    turn.reply.report = {**payload, "document_id": doc.id, "filename": name}
    return _finish_turn(db, patient, conv, turn, f"📎 {name}")


@router.get("/assistant/conversations", summary="Your conversations with the assistant")
def conversations(patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    rows = db.scalars(select(Conversation).where(Conversation.patient_id == patient.id)
                      .order_by(Conversation.updated_at.desc()).limit(50)).all()
    return [{"id": c.id, "title": c.title, "status": c.status, "created_at": c.created_at,
             "updated_at": c.updated_at} for c in rows]


@router.get("/assistant/conversations/{conversation_id}", summary="One conversation with all messages")
def conversation(conversation_id: str, patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    conv = db.get(Conversation, conversation_id)
    if conv is None or conv.patient_id != patient.id:
        raise HTTPException(404, "Conversation not found")
    msgs = []
    for m in conv.messages:
        payload = None
        if m.payload_json:
            try:
                payload = json.loads(m.payload_json)
            except ValueError:
                payload = None
        msgs.append({"id": m.id, "role": m.role, "content": m.content, "reply": payload, "created_at": m.created_at})
    return {"id": conv.id, "title": conv.title, "status": conv.status, "created_at": conv.created_at,
            "stage": json.loads(conv.state_json or "{}").get("stage", "collecting"), "messages": msgs}


@router.delete("/assistant/conversations/{conversation_id}", status_code=204,
               summary="Delete a conversation and its history entries")
def delete_conversation(conversation_id: str, patient: Patient = Depends(current_patient),
                        db: Session = Depends(get_db)):
    conv = db.get(Conversation, conversation_id)
    if conv is None or conv.patient_id != patient.id:
        raise HTTPException(404, "Conversation not found")
    for model in (PatientHistory, UploadedDocument):
        for row in db.scalars(select(model).where(model.conversation_id == conv.id)):
            db.delete(row)
    for ev in db.scalars(select(EmergencyEvent).where(EmergencyEvent.conversation_id == conv.id)):
        ev.conversation_id = None
    db.delete(conv)
    db.add(AuditLog(actor=patient.id, action="conversation.deleted", reference=conversation_id))
    db.commit()


@router.get("/assistant/capabilities", summary="Which optional AI components are active")
def capabilities(_: Patient = Depends(current_patient)):
    from app import ambulance, geo
    return {"llm": llm.model_name, "ocr": "tesseract" if files.tesseract_available() else
            ("llm-vision" if llm.enabled else "none"), "engine": agent.engine_name(),
            "max_followup_turns": agent.MAX_FOLLOWUP_TURNS, "maps": geo.provider(), "ambulance": ambulance.MODE,
            "accepted_files": ["txt", "pdf", "jpeg"], "max_file_mb": files.MAX_BYTES // (1024 * 1024)}


@router.get("/history", summary="Your previous assessments (patient history)")
def history(patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    rows = db.scalars(select(PatientHistory).where(PatientHistory.patient_id == patient.id)
                      .order_by(PatientHistory.created_at.desc()).limit(100)).all()
    return [{"id": h.id, "conversation_id": h.conversation_id, "chief_complaint": h.chief_complaint,
             "symptoms": [s for s in h.symptoms.split(",") if s], "department_code": h.department_code,
             "risk_category": h.risk_category, "triage_level": h.triage_level, "top_condition": h.top_condition,
             "trigger_source": h.trigger_source, "model_version": h.model_version, "llm_model": h.llm_model,
             "created_at": h.created_at} for h in rows]
