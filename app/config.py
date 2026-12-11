"""Application settings, read from environment variables (or backend/.env)."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


def _load_dotenv() -> None:
    env = BACKEND_DIR / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _secret_key() -> str:
    """Use SECRET_KEY if set, otherwise generate one once and keep it in data/."""
    if os.getenv("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = DATA_DIR / ".secret_key"
    if not path.exists():
        path.write_text(secrets.token_urlsafe(48))
    return path.read_text().strip()


_load_dotenv()


class Settings:
    app_name = "AI-Health System"
    app_version = "1.0.0"
    secret_key = _secret_key()
    database_url = os.getenv("DATABASE_URL", f"sqlite:///{(DATA_DIR / 'aihealth.db').as_posix()}")
    jwt_algorithm = "HS256"
    jwt_expire_minutes = int(os.getenv("JWT_EXPIRE_MINUTES", "720"))

    # OTP delivery: "demo" shows the code on screen and in the server console; "brevo_email" emails it,
    # "brevo_sms" or "twilio" send a real SMS. "brevo" is accepted as a short name for "brevo_sms".
    otp_mode = {"brevo": "brevo_sms"}.get(os.getenv("OTP_MODE", "demo").strip().lower(),
                                         os.getenv("OTP_MODE", "demo").strip().lower())
    # If true, a failed SMS/email falls back to showing the code on screen (handy for a live demo, never in production).
    otp_demo_fallback = os.getenv("OTP_DEMO_FALLBACK", "false").strip().lower() in ("1", "true", "yes")
    otp_length = 6
    otp_ttl_seconds = int(os.getenv("OTP_TTL_SECONDS", "300"))
    otp_max_attempts = int(os.getenv("OTP_MAX_ATTEMPTS", "5"))
    otp_resend_cooldown_seconds = int(os.getenv("OTP_RESEND_COOLDOWN_SECONDS", "30"))
    otp_max_per_hour = int(os.getenv("OTP_MAX_PER_HOUR", "10"))

    twilio_account_sid = os.getenv("TWILIO_ACCOUNT_SID", "")
    twilio_auth_token = os.getenv("TWILIO_AUTH_TOKEN", "")
    twilio_from_number = os.getenv("TWILIO_FROM_NUMBER", "")

    brevo_api_key = os.getenv("BREVO_API_KEY", "").strip()
    brevo_sms_sender = os.getenv("BREVO_SMS_SENDER", "AIHealth").strip()      # max 11 letters/digits
    brevo_sender_email = os.getenv("BREVO_SENDER_EMAIL", "").strip()          # must be verified in Brevo
    brevo_sender_name = os.getenv("BREVO_SENDER_NAME", "AI-Health System").strip()

    clinic_timezone = os.getenv("CLINIC_TIMEZONE", "Asia/Kolkata")
    supported_languages = ("en", "hi", "pa")
    cors_origins = [o for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o]


settings = Settings()
