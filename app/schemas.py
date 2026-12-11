"""Pydantic request/response schemas."""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

Language = Literal["en", "hi", "pa"]
Purpose = Literal["signup", "login"]


def normalize_phone(value: str) -> str:
    """Accept '9876543210', '+91 98765 43210', '09876543210' or any E.164 number."""
    raw = re.sub(r"[\s\-()]", "", value or "")
    if re.fullmatch(r"0?[6-9]\d{9}", raw):
        return "+91" + raw[-10:]
    if re.fullmatch(r"(\+?91)[6-9]\d{9}", raw):
        return "+91" + raw[-10:]
    if re.fullmatch(r"\+[1-9]\d{7,14}", raw):
        return raw
    raise ValueError("Enter a valid mobile number (10-digit Indian number or +country code)")


EMAIL_RE = re.compile(r"[A-Za-z0-9._%+'-]{1,64}@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def normalize_email(value: Optional[str]) -> Optional[str]:
    """'' or None -> None; otherwise a lower-case, validated address."""
    v = (value or "").strip().lower()
    if not v:
        return None
    if len(v) > 254 or not EMAIL_RE.fullmatch(v):
        raise ValueError("Enter a valid email address, for example name@gmail.com")
    return v


class PhoneIn(BaseModel):
    phone: str

    @field_validator("phone")
    @classmethod
    def _phone(cls, v: str) -> str:
        return normalize_phone(v)


class SignupIn(PhoneIn):
    name: str = Field(min_length=2, max_length=100)
    email: Optional[str] = None
    language: Language = "en"
    gender: Optional[Literal["female", "male", "other", "prefer_not"]] = None
    date_of_birth: Optional[date] = None

    @field_validator("email")
    @classmethod
    def _email(cls, v: Optional[str]) -> Optional[str]:
        return normalize_email(v)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = " ".join(v.split())
        if not re.fullmatch(r"[^\d<>{}\[\]@#$%^*=+|\\/~`]{2,100}", v):
            raise ValueError("Name may contain letters, spaces, dots and hyphens only")
        return v

    @field_validator("date_of_birth")
    @classmethod
    def _dob(cls, v: Optional[date]) -> Optional[date]:
        if v and (v > date.today() or v.year < 1900):
            raise ValueError("Enter a valid date of birth")
        return v


class SendOtpIn(PhoneIn):
    purpose: Purpose


class SendOtpOut(BaseModel):
    message: str
    phone: str
    expires_in: int
    resend_after: int
    delivery: Literal["demo", "sms", "email"]
    sent_to: Optional[str] = None   # masked phone number or email address the code went to
    demo_otp: Optional[str] = None  # only present in demo mode


class VerifyOtpIn(PhoneIn):
    purpose: Purpose
    code: str = Field(pattern=r"^\d{6}$")


class PatientOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    phone: str
    email: Optional[str] = None
    gender: Optional[str]
    date_of_birth: Optional[date]
    language: str
    phone_verified: bool
    onboarding_completed: bool
    created_at: datetime
    last_login_at: Optional[datetime]


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    patient: PatientOut


class PatientUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=100)
    email: Optional[str] = None

    @field_validator("email")
    @classmethod
    def _email(cls, v: Optional[str]) -> Optional[str]:
        return normalize_email(v)
    language: Optional[Language] = None
    gender: Optional[Literal["female", "male", "other", "prefer_not"]] = None
    date_of_birth: Optional[date] = None


class SlotOut(BaseModel):
    day_of_week: int
    day: str
    start_time: str
    end_time: str


class DepartmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    code: str
    name: str
    description: str
    doctor_count: int = 0


class DoctorOut(BaseModel):
    id: int
    name: str
    department: DepartmentOut
    qualification: str
    experience_years: int
    languages: list[str]
    room: str
    consultation_fee: int
    on_leave: bool
    available_days: list[str]
    slots: list[SlotOut]
    available_on_selected_day: Optional[bool] = None
    available_now: bool


class PredictIn(BaseModel):
    symptoms: list[str] = Field(min_length=1, max_length=40)


class Prediction(BaseModel):
    disease: str
    probability: float
    department_code: str
    department: str
    urgency_level: int
    urgency_label: str
    description: str = ""


class PredictOut(BaseModel):
    model_version: str
    predictions: list[Prediction]
    recommended_department: str
    recommended_department_code: str
    urgency_level: int
    urgency_label: str
    unknown_symptoms: list[str]
    disclaimer: str
