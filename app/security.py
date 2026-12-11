"""JWT sessions and OTP hashing."""
from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import Patient

bearer = HTTPBearer(auto_error=False)


def generate_otp() -> str:
    return "".join(secrets.choice("0123456789") for _ in range(settings.otp_length))


def hash_otp(phone: str, purpose: str, code: str) -> str:
    msg = f"{phone}|{purpose}|{code}".encode()
    return hmac.new(settings.secret_key.encode(), msg, hashlib.sha256).hexdigest()


def otp_matches(stored_hash: str, phone: str, purpose: str, code: str) -> bool:
    return hmac.compare_digest(stored_hash, hash_otp(phone, purpose, code))


def create_access_token(patient_id: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {"sub": patient_id, "iat": now, "exp": now + timedelta(minutes=settings.jwt_expire_minutes),
               "type": "access"}
    return jwt.encode(payload, settings.secret_key, algorithm=settings.jwt_algorithm)


def current_patient(creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
                    db: Session = Depends(get_db)) -> Patient:
    unauthorized = HTTPException(status.HTTP_401_UNAUTHORIZED, "Please sign in again",
                                 headers={"WWW-Authenticate": "Bearer"})
    if creds is None:
        raise unauthorized
    try:
        payload = jwt.decode(creds.credentials, settings.secret_key, algorithms=[settings.jwt_algorithm])
    except jwt.PyJWTError:
        raise unauthorized
    patient = db.get(Patient, payload.get("sub"))
    if patient is None or not patient.phone_verified:
        raise unauthorized
    return patient
