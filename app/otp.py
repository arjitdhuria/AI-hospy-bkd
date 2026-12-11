"""OTP issuing, delivery and verification with expiry, cooldown and attempt limits."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import notify
from app.config import settings
from app.models import OTPRequest, utcnow
from app.security import generate_otp, hash_otp, otp_matches

log = logging.getLogger("aihealth.otp")


def _too_many(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, detail)


def issue_otp(db: Session, phone: str, purpose: str) -> tuple[str, OTPRequest]:
    now = utcnow()
    last = db.scalar(select(OTPRequest).where(OTPRequest.phone == phone)
                     .order_by(OTPRequest.created_at.desc()).limit(1))
    if last and (now - last.created_at).total_seconds() < settings.otp_resend_cooldown_seconds:
        wait = settings.otp_resend_cooldown_seconds - int((now - last.created_at).total_seconds())
        raise _too_many(f"Please wait {wait} seconds before requesting a new OTP")
    sent_last_hour = db.scalar(select(func.count(OTPRequest.id)).where(
        OTPRequest.phone == phone, OTPRequest.created_at > now - timedelta(hours=1)))
    if sent_last_hour >= settings.otp_max_per_hour:
        raise _too_many("Too many OTP requests for this number. Try again in an hour.")

    # Invalidate earlier unused codes for this number and purpose.
    for old in db.scalars(select(OTPRequest).where(OTPRequest.phone == phone, OTPRequest.purpose == purpose,
                                                   OTPRequest.consumed.is_(False))):
        old.consumed = True

    code = generate_otp()
    req = OTPRequest(phone=phone, purpose=purpose, code_hash=hash_otp(phone, purpose, code),
                     expires_at=now + timedelta(seconds=settings.otp_ttl_seconds))
    db.add(req)
    db.commit()
    return code, req


def delivery_channel() -> str:
    """What the patient should expect: 'email', 'sms' or 'demo' (shown on the sign-up page)."""
    return {"brevo_email": "email", "brevo_sms": "sms", "twilio": "sms"}.get(settings.otp_mode, "demo")


def config_problem() -> str | None:
    """A missing setting for the chosen OTP mode, or None when everything needed is present."""
    m = settings.otp_mode
    if m in ("brevo_sms", "brevo_email") and not settings.brevo_api_key:
        return "BREVO_API_KEY is not set"
    if m == "brevo_email" and not settings.brevo_sender_email:
        return "BREVO_SENDER_EMAIL is not set"
    if m == "brevo_sms" and not (settings.brevo_sms_sender.isalnum() and len(settings.brevo_sms_sender) <= 11):
        return "BREVO_SMS_SENDER must be up to 11 letters/digits"
    if m == "twilio" and not (settings.twilio_account_sid and settings.twilio_auth_token and settings.twilio_from_number):
        return "TWILIO_* settings are not set"
    if m not in ("demo", "brevo_sms", "brevo_email", "twilio"):
        return f"unknown OTP_MODE '{m}' (use demo, brevo_email, brevo_sms or twilio)"
    return None


def deliver_otp(phone: str, code: str, email: str | None = None, name: str | None = None) -> tuple[str, str | None]:
    """Sends the code and returns (channel, masked destination). Channel is 'demo', 'sms' or 'email'."""
    minutes = max(1, settings.otp_ttl_seconds // 60)
    text = (f"{code} is your AI-Health verification code. It expires in {minutes} minutes. "
            "Do not share it with anyone.")
    mode = settings.otp_mode
    if mode == "demo":
        print(f"\n[DEMO OTP] {phone}: {code}\n", flush=True)
        return "demo", None
    try:
        problem = config_problem()
        if problem:
            raise notify.DeliveryError(f"OTP service is not configured ({problem})")
        if mode == "brevo_email":
            if not email:
                raise HTTPException(status.HTTP_400_BAD_REQUEST,
                                    "No email address is saved for this account, so the code cannot be sent.")
            notify.brevo_email(settings.brevo_api_key, settings.brevo_sender_email, settings.brevo_sender_name,
                               email, name, f"Your AI-Health verification code: {code}", text, code)
            return "email", notify.mask_email(email)
        if mode == "brevo_sms":
            notify.brevo_sms(settings.brevo_api_key, settings.brevo_sms_sender, phone, text)
        else:  # twilio
            notify.twilio_sms(settings.twilio_account_sid, settings.twilio_auth_token,
                              settings.twilio_from_number, phone, text)
        return "sms", notify.mask_phone(phone)
    except notify.DeliveryError as exc:
        log.error("OTP delivery via %s failed: %s", mode, exc)
        if settings.otp_demo_fallback:
            print(f"\n[DEMO OTP - fallback because {mode} failed] {phone}: {code}\n", flush=True)
            return "demo", None
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Could not send the code: {exc}. Please try again.")


def verify_otp(db: Session, phone: str, purpose: str, code: str) -> None:
    req = db.scalar(select(OTPRequest).where(OTPRequest.phone == phone, OTPRequest.purpose == purpose,
                                             OTPRequest.consumed.is_(False))
                    .order_by(OTPRequest.created_at.desc()).limit(1))
    invalid = HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid or expired OTP. Request a new one.")
    if req is None:
        raise invalid
    if req.expires_at < utcnow():
        req.consumed = True
        db.commit()
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "This OTP has expired. Request a new one.")
    if req.attempts >= settings.otp_max_attempts:
        req.consumed = True
        db.commit()
        raise _too_many("Too many wrong attempts. Request a new OTP.")
    if not otp_matches(req.code_hash, phone, purpose, code):
        req.attempts += 1
        left = settings.otp_max_attempts - req.attempts
        if left <= 0:
            req.consumed = True
        db.commit()
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            f"Incorrect OTP. {left} attempt(s) left." if left > 0 else
                            "Too many wrong attempts. Request a new OTP.")
    req.consumed = True
    db.commit()
