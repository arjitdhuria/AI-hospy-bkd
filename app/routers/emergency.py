"""Module 03: emergency workflow, nearby hospitals / doctors (maps) and ambulance tracking."""
from __future__ import annotations

import json
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import ambulance, geo
from app.ai.rag import kb
from app.ai.schemas import DEPARTMENTS
from app.database import get_db
from app.models import AuditLog, EmergencyEvent, Patient, utcnow
from app.security import current_patient

router = APIRouter(prefix="/api", tags=["Emergency, maps & ambulance"])

Lat = Query(..., ge=-90, le=90)
Lng = Query(..., ge=-180, le=180)


class HospitalIn(BaseModel):
    name: str = Field(max_length=160)
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    phone: Optional[str] = Field(default=None, max_length=40)


class SosIn(BaseModel):
    event_id: Optional[str] = None
    conversation_id: Optional[str] = None
    lat: Optional[float] = Field(default=None, ge=-90, le=90)
    lng: Optional[float] = Field(default=None, ge=-180, le=180)
    hospital: Optional[HospitalIn] = None
    reason: Optional[str] = Field(default=None, max_length=200)
    request_ambulance: bool = True


class ResolveIn(BaseModel):
    status: Literal["resolved", "cancelled"] = "resolved"


def _event_out(ev: EmergencyEvent) -> dict:
    amb = json.loads(ev.ambulance_json) if ev.ambulance_json else None
    return {"id": ev.id, "status": ev.status, "risk_level": ev.risk_level, "trigger_source": ev.trigger_source,
            "reason": ev.reason, "conversation_id": ev.conversation_id,
            "location": {"lat": ev.latitude, "lng": ev.longitude} if ev.latitude is not None else None,
            "hospital": {"name": ev.hospital_name, "lat": ev.hospital_latitude, "lng": ev.hospital_longitude,
                         **geo.maps_links(ev.hospital_latitude, ev.hospital_longitude, ev.hospital_name)}
            if ev.hospital_latitude is not None else None,
            "ambulance": ambulance.status(amb) if amb else None,
            "created_at": ev.created_at, "resolved_at": ev.resolved_at}


def _own_event(db: Session, patient: Patient, event_id: str) -> EmergencyEvent:
    ev = db.get(EmergencyEvent, event_id)
    if ev is None or ev.patient_id != patient.id:
        raise HTTPException(404, "Emergency event not found")
    return ev


@router.get("/emergency/hospitals", summary="Nearby hospitals for the emergency screen")
def hospitals(lat: float = Lat, lng: float = Lng, radius_km: float = Query(8, ge=1, le=30),
              _: Patient = Depends(current_patient)):
    return geo.nearby_hospitals(lat, lng, radius_km)


@router.get("/places/doctors", summary="Nearby doctors / clinics for a department (maps)")
def nearby_doctors(lat: float = Lat, lng: float = Lng, department: str = Query("GENMED"),
                   radius_km: float = Query(8, ge=1, le=30), _: Patient = Depends(current_patient)):
    department = department.upper()
    if department not in DEPARTMENTS:
        raise HTTPException(422, "Unknown department code")
    return {**geo.nearby_doctors(lat, lng, department, radius_km), "department": department}


@router.get("/emergency/first-aid", summary="First-aid steps shown while waiting for help")
def first_aid():
    return kb.first_aid_all()


@router.post("/emergency/sos", summary="Start the SOS / ambulance workflow (creates or updates an emergency event)")
def sos(body: SosIn, patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    ev = _own_event(db, patient, body.event_id) if body.event_id else None
    if ev is None:
        ev = EmergencyEvent(patient_id=patient.id, conversation_id=body.conversation_id, risk_level=1,
                            trigger_source="manual_sos", reason=(body.reason or "SOS pressed by patient")[:200])
        db.add(ev)
    ev.status = "active"
    if body.lat is not None and body.lng is not None:
        ev.latitude, ev.longitude = body.lat, body.lng
    hospital = body.hospital.model_dump() if body.hospital else None
    if hospital is None and ev.latitude is not None:
        found = geo.nearby_hospitals(ev.latitude, ev.longitude).get("places", [])
        if found:
            hospital = {k: found[0][k] for k in ("name", "lat", "lng", "phone")}
    if hospital:
        ev.hospital_name, ev.hospital_latitude, ev.hospital_longitude = \
            hospital["name"][:160], hospital["lat"], hospital["lng"]
    if body.request_ambulance:
        ev.ambulance_json = json.dumps(ambulance.dispatch(ev.latitude, ev.longitude, hospital))
    db.flush()
    db.add(AuditLog(actor=patient.id, action="emergency.sos", reference=ev.id))
    db.commit()
    return _event_out(ev)


@router.get("/emergency/active", summary="The patient's active emergency, if any")
def active(patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    ev = db.scalar(select(EmergencyEvent).where(EmergencyEvent.patient_id == patient.id,
                                                EmergencyEvent.status == "active")
                   .order_by(EmergencyEvent.created_at.desc()).limit(1))
    return _event_out(ev) if ev else None


@router.get("/emergency/events/{event_id}", summary="Emergency event status")
def event(event_id: str, patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    return _event_out(_own_event(db, patient, event_id))


@router.get("/emergency/ambulance/{event_id}", summary="Ambulance status and live location")
def ambulance_status(event_id: str, patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    ev = _own_event(db, patient, event_id)
    out = _event_out(ev)
    if out["ambulance"] is None:
        raise HTTPException(404, "No ambulance has been requested for this event")
    return out["ambulance"]


@router.post("/emergency/{event_id}/resolve", summary="Close the emergency and return to the app")
def resolve(event_id: str, body: ResolveIn, patient: Patient = Depends(current_patient),
            db: Session = Depends(get_db)):
    ev = _own_event(db, patient, event_id)
    ev.status, ev.resolved_at = body.status, utcnow()
    db.add(AuditLog(actor=patient.id, action=f"emergency.{body.status}", reference=ev.id))
    db.commit()
    return _event_out(ev)


@router.get("/emergency/history", summary="Your emergency events")
def emergency_history(patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    rows = db.scalars(select(EmergencyEvent).where(EmergencyEvent.patient_id == patient.id)
                      .order_by(EmergencyEvent.created_at.desc()).limit(30)).all()
    return [_event_out(e) for e in rows]
