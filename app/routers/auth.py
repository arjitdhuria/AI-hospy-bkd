from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import AuditLog, Patient, utcnow
from app.otp import deliver_otp, delivery_channel, issue_otp, verify_otp
from app.schemas import PatientOut, SendOtpIn, SendOtpOut, SignupIn, TokenOut, VerifyOtpIn
from app.security import create_access_token, current_patient

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


def _send(db: Session, patient: Patient, purpose: str) -> SendOtpOut:
    # Check before issuing a code, so a missing email does not use up the resend cooldown.
    if delivery_channel() == "email" and not patient.email:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            "No email address is saved for this account. Codes are sent by email, so please add "
                            "your email: sign up again with it, or ask the admin to sign you in and add it in Profile.")
    code, _ = issue_otp(db, patient.phone, purpose)
    channel, sent_to = deliver_otp(patient.phone, code, email=patient.email, name=patient.name)
    message = {"sms": f"OTP sent by SMS to {sent_to}", "email": f"OTP sent by email to {sent_to}"}.get(
        channel, "Demo mode: OTP shown on screen (no SMS or email sent)")
    return SendOtpOut(message=message, phone=patient.phone, expires_in=settings.otp_ttl_seconds,
                      resend_after=settings.otp_resend_cooldown_seconds, delivery=channel, sent_to=sent_to,
                      demo_otp=code if channel == "demo" else None)


@router.post("/signup", response_model=SendOtpOut, status_code=201,
             summary="Register a patient and send a verification OTP")
def signup(body: SignupIn, db: Session = Depends(get_db)):
    patient = db.scalar(select(Patient).where(Patient.phone == body.phone))
    if patient and patient.phone_verified:
        raise HTTPException(status.HTTP_409_CONFLICT, "This mobile number is already registered. Please sign in.")
    if delivery_channel() == "email" and not body.email:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                            "Please enter your email address. The verification code is sent by email.")
    if patient is None:
        patient = Patient(phone=body.phone, name=body.name)
        db.add(patient)
    patient.name, patient.language = body.name, body.language
    if body.email:
        patient.email = body.email
    patient.gender, patient.date_of_birth = body.gender, body.date_of_birth
    db.commit()
    return _send(db, patient, "signup")


@router.post("/send-otp", response_model=SendOtpOut, summary="Request (or resend) an OTP")
def send_otp(body: SendOtpIn, db: Session = Depends(get_db)):
    patient = db.scalar(select(Patient).where(Patient.phone == body.phone))
    if body.purpose == "login" and (patient is None or not patient.phone_verified):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No account found for this number. Please sign up first.")
    if body.purpose == "signup" and (patient is None or patient.phone_verified):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Start the sign-up form again.")
    return _send(db, patient, body.purpose)


@router.post("/verify-otp", response_model=TokenOut, summary="Verify OTP and start a session")
def verify(body: VerifyOtpIn, db: Session = Depends(get_db)):
    patient = db.scalar(select(Patient).where(Patient.phone == body.phone))
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No account found for this number.")
    verify_otp(db, body.phone, body.purpose, body.code)
    patient.phone_verified = True
    patient.last_login_at = utcnow()
    db.add(AuditLog(actor=patient.id, action=f"auth.{body.purpose}", reference=patient.phone[-4:]))
    db.commit()
    return TokenOut(access_token=create_access_token(patient.id), expires_in=settings.jwt_expire_minutes * 60,
                    patient=PatientOut.model_validate(patient))


@router.post("/logout", status_code=204, summary="End the session (client discards the token)")
def logout(patient: Patient = Depends(current_patient), db: Session = Depends(get_db)):
    db.add(AuditLog(actor=patient.id, action="auth.logout"))
    db.commit()


@router.get("/me", response_model=PatientOut, include_in_schema=False)
def me_alias(patient: Patient = Depends(current_patient)):
    return patient
