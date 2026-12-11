"""Sends one-time codes over plain HTTPS: Brevo SMS, Brevo email or Twilio SMS.

Kept free of web-framework imports so it can be unit-tested on its own. Every function raises DeliveryError with a
short, safe reason (never the API key) when the provider refuses the message.
"""
from __future__ import annotations

import html
import logging

import httpx

log = logging.getLogger("aihealth.notify")
BREVO_API = "https://api.brevo.com/v3"


class DeliveryError(Exception):
    """The provider did not accept the message. str(exc) is safe to show to the user."""


def mask_phone(phone: str) -> str:
    """+919876543210 -> +91 ••••• 43210 (enough to recognise the number, not enough to copy it)."""
    if phone.startswith("+91") and len(phone) == 13:
        return f"+91 ••••• {phone[-5:]}"
    return phone[:3] + "•" * max(0, len(phone) - 7) + phone[-4:]


def mask_email(email: str) -> str:
    """rohan.kumar@gmail.com -> r••••••••@gmail.com"""
    local, _, domain = email.partition("@")
    return (local[:1] + "•" * min(max(len(local) - 1, 3), 8)) + "@" + domain


# Brevo error codes -> what to tell the person (and the developer reading the server log)
_BREVO_REASONS = {
    "unauthorized": "the Brevo API key is not valid",
    "api-key not found": "the Brevo API key is not valid",
    "Authentication failed": "the Brevo API key is not valid",
    "not_enough_credits": "the Brevo account has no SMS credits left",
    "Insufficient credits": "the Brevo account has no SMS credits left",
    "account_under_validation": "the Brevo account is still being validated by Brevo",
    "permission_denied": "the Brevo account is not allowed to send this message",
}


def _brevo_reason(r: httpx.Response) -> str:
    try:
        body = r.json()
    except ValueError:
        body = {}
    code, message = str(body.get("code", "")), str(body.get("message", ""))
    if code in _BREVO_REASONS:
        return _BREVO_REASONS[code]
    if r.status_code in (401, 403):
        return "the Brevo API key is not valid or the IP address is not authorised in Brevo"
    if "sender" in message.lower():
        return "the sender is not verified in Brevo (" + message[:120] + ")"
    return (message or code or f"HTTP {r.status_code}")[:160]


def _post_brevo(path: str, api_key: str, payload: dict, timeout: float) -> dict:
    try:
        r = httpx.post(BREVO_API + path, json=payload, timeout=timeout,
                       headers={"api-key": api_key, "accept": "application/json", "content-type": "application/json"})
    except httpx.HTTPError as exc:  # no internet, DNS failure, timeout
        raise DeliveryError("could not reach Brevo (check the internet connection)") from exc
    if r.status_code >= 400:
        reason = _brevo_reason(r)
        log.error("Brevo %s refused the message: %s (HTTP %s)", path, reason, r.status_code)
        raise DeliveryError(reason)
    try:
        return r.json()
    except ValueError:
        return {}


def brevo_sms(api_key: str, sender: str, phone: str, text: str, timeout: float = 10) -> str:
    """POST /v3/transactionalSMS/send. Returns Brevo's messageId."""
    payload = {"sender": sender, "recipient": phone.lstrip("+"), "content": text,
               "type": "transactional", "tag": "otp"}
    return str(_post_brevo("/transactionalSMS/send", api_key, payload, timeout).get("messageId", ""))


def brevo_email(api_key: str, sender_email: str, sender_name: str, to_email: str, to_name: str | None,
                subject: str, text: str, code: str, timeout: float = 10) -> str:
    """POST /v3/smtp/email. The sender address must be verified in the Brevo account. Returns the messageId."""
    body = html.escape(text)
    html_content = (
        "<div style='font-family:Arial,sans-serif;max-width:420px;margin:auto;padding:24px;border:1px solid #e3ece9;"
        "border-radius:12px'><h2 style='color:#0f6b5f;margin:0 0 12px'>AI-Health System</h2>"
        f"<p style='font-size:15px;color:#333'>{body}</p>"
        f"<p style='font-size:32px;letter-spacing:8px;font-weight:bold;color:#0f6b5f;margin:16px 0'>{html.escape(code)}</p>"
        "<p style='font-size:12px;color:#777'>If you did not ask for this code, you can ignore this email. "
        "Never share this code with anyone.</p></div>")
    payload = {"sender": {"name": sender_name, "email": sender_email},
               "to": [{"email": to_email, **({"name": to_name} if to_name else {})}],
               "subject": subject, "textContent": text, "htmlContent": html_content, "tags": ["otp"]}
    return str(_post_brevo("/smtp/email", api_key, payload, timeout).get("messageId", ""))


def twilio_sms(account_sid: str, auth_token: str, from_number: str, phone: str, text: str,
               timeout: float = 10) -> str:
    url = f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Messages.json"
    try:
        r = httpx.post(url, data={"To": phone, "From": from_number, "Body": text},
                       auth=(account_sid, auth_token), timeout=timeout)
    except httpx.HTTPError as exc:
        raise DeliveryError("could not reach Twilio (check the internet connection)") from exc
    if r.status_code >= 400:
        try:
            reason = str(r.json().get("message", ""))[:160]
        except ValueError:
            reason = f"HTTP {r.status_code}"
        log.error("Twilio refused the SMS: %s", reason)
        raise DeliveryError(reason or f"HTTP {r.status_code}")
    return str(r.json().get("sid", ""))
