"""Real OTP delivery through Brevo (SMS and email), tested with a fake HTTP layer - no network, no credits used."""
import httpx
import pytest

from app import notify

fastapi = pytest.importorskip("fastapi")


@pytest.fixture
def brevo(monkeypatch):
    sent, replies = [], []

    def fake_post(url, json=None, data=None, headers=None, auth=None, timeout=None):
        sent.append({"url": url, "json": json, "headers": headers})
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return httpx.Response(r[0], json=r[1], request=httpx.Request("POST", url))
    monkeypatch.setattr(notify.httpx, "post", fake_post)
    return sent, replies


@pytest.fixture
def settings(monkeypatch):
    from app.config import settings as s
    for k, v in {"brevo_api_key": "xkeysib-test", "brevo_sms_sender": "AIHealth", "otp_demo_fallback": False,
                 "brevo_sender_email": "aihealth.pec@gmail.com", "brevo_sender_name": "AI-Health System"}.items():
        monkeypatch.setattr(s, k, v)
    return s


def test_brevo_sms_request(brevo, settings, monkeypatch):
    from app import otp
    sent, replies = brevo
    monkeypatch.setattr(settings, "otp_mode", "brevo_sms")
    replies.append((201, {"messageId": 1}))
    assert otp.deliver_otp("+919876543210", "482913") == ("sms", "+91 ••••• 43210")
    req = sent[0]
    assert req["url"] == "https://api.brevo.com/v3/transactionalSMS/send"
    assert req["headers"]["api-key"] == "xkeysib-test"
    assert req["json"]["recipient"] == "919876543210" and req["json"]["sender"] == "AIHealth"
    assert "482913" in req["json"]["content"] and len(req["json"]["content"]) <= 160


def test_brevo_email_request(brevo, settings, monkeypatch):
    from app import otp
    sent, replies = brevo
    monkeypatch.setattr(settings, "otp_mode", "brevo_email")
    replies.append((201, {"messageId": "<x@relay>"}))
    channel, to = otp.deliver_otp("+919876543210", "482913", email="rohan.kumar@gmail.com", name="Rohan")
    assert (channel, to) == ("email", "r••••••••@gmail.com")
    body = sent[0]["json"]
    assert sent[0]["url"] == "https://api.brevo.com/v3/smtp/email"
    assert body["to"][0]["email"] == "rohan.kumar@gmail.com" and "482913" in body["htmlContent"]


@pytest.mark.parametrize("reply,reason", [
    ((401, {"code": "unauthorized"}), "API key is not valid"),
    ((400, {"code": "not_enough_credits"}), "no SMS credits"),
    (httpx.ConnectError("dns"), "could not reach Brevo"),
])
def test_brevo_errors_are_explained(brevo, settings, monkeypatch, reply, reason):
    from app import otp
    _, replies = brevo
    monkeypatch.setattr(settings, "otp_mode", "brevo_sms")
    replies.append(reply)
    with pytest.raises(fastapi.HTTPException) as e:
        otp.deliver_otp("+919876543210", "1")
    assert e.value.status_code == 502 and reason in e.value.detail


def test_demo_fallback(brevo, settings, monkeypatch):
    from app import otp
    _, replies = brevo
    monkeypatch.setattr(settings, "otp_mode", "brevo_sms")
    monkeypatch.setattr(settings, "otp_demo_fallback", True)
    replies.append((400, {"code": "not_enough_credits"}))
    assert otp.deliver_otp("+919876543210", "1") == ("demo", None)


def test_email_mode_needs_an_email(brevo, settings, monkeypatch):
    from app import otp
    sent, _ = brevo
    monkeypatch.setattr(settings, "otp_mode", "brevo_email")
    with pytest.raises(fastapi.HTTPException) as e:
        otp.deliver_otp("+919876543210", "1", email=None)
    assert e.value.status_code == 400 and not sent
