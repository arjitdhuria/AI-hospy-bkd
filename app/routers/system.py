from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.ml_service import model_service
from app.models import Department
from app.routers.doctors import clinic_now
from app.schemas import PredictIn, PredictOut
from app.security import current_patient

router = APIRouter(prefix="/api", tags=["Health check & symptom check"])


@router.get("/status", summary="Server health check")
def app_status(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    ok = db_ok and model_service.ready
    from app.otp import delivery_channel
    return {"app": settings.app_name, "status": "ok" if ok else "unavailable",
            "server_time": clinic_now().isoformat(timespec="seconds"),
            "otp_delivery": delivery_channel()}  # demo | sms | email: tells the sign-up page what to ask for


def _require_model():
    if not model_service.ready:
        raise HTTPException(503, "Symptom check is temporarily unavailable")


@router.get("/ml/symptoms", summary="Symptoms that can be selected in the symptom check")
def symptoms():
    _require_model()
    return model_service.symptoms()


@router.post("/ml/predict", response_model=PredictOut,
             summary="Symptom check: symptoms -> likely conditions, department and urgency")
def predict(body: PredictIn, _=Depends(current_patient), db: Session = Depends(get_db)):
    _require_model()
    names = dict(db.execute(select(Department.code, Department.name)).all())
    try:
        return model_service.predict(body.symptoms, names)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
