from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import AuditLog, Patient
from app.schemas import PatientOut, PatientUpdate
from app.security import current_patient

router = APIRouter(prefix="/api/me", tags=["Patient profile"])


class OnboardingIn(BaseModel):
    completed: bool = True


@router.get("", response_model=PatientOut, summary="Current patient profile")
def get_me(patient: Patient = Depends(current_patient)):
    return patient


@router.patch("", response_model=PatientOut, summary="Update name, language, gender or date of birth")
def update_me(body: PatientUpdate, patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    for field, value in body.model_dump(exclude_unset=True).items():
        if field == "name" and value:
            value = " ".join(value.split())
        setattr(patient, field, value)
    db.commit()
    return patient


@router.post("/onboarding", response_model=PatientOut, summary="Save one-time guidance completion state")
def onboarding(body: OnboardingIn, patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    patient.onboarding_completed = body.completed
    db.add(AuditLog(actor=patient.id, action="onboarding.completed" if body.completed else "onboarding.reset"))
    db.commit()
    return patient


@router.get("/account-status", summary="Application/account status checklist for the dashboard")
def account_status(patient: Patient = Depends(current_patient)):
    items = [
        {"key": "account_created", "done": True},
        {"key": "phone_verified", "done": patient.phone_verified},
        {"key": "onboarding_completed", "done": patient.onboarding_completed},
        {"key": "profile_completed", "done": bool(patient.gender and patient.date_of_birth)},
    ]
    done = sum(i["done"] for i in items)
    return {"items": items, "completed": done, "total": len(items),
            "status": "active" if done == len(items) else "action_needed"}
