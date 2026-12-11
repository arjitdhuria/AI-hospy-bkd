"""API tests for Module 01. Run from the backend folder:  python -m pytest -q"""
import os
import tempfile

os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"
os.environ["OTP_MODE"] = "demo"
os.environ["OTP_RESEND_COOLDOWN_SECONDS"] = "0"
os.environ["OTP_MAX_PER_HOUR"] = "100"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def signup_and_login(client, phone="9812345678", name="Aman Preet"):
    r = client.post("/api/auth/signup", json={"name": name, "phone": phone, "language": "hi"})
    assert r.status_code == 201, r.text
    code = r.json()["demo_otp"]
    r = client.post("/api/auth/verify-otp", json={"phone": phone, "purpose": "signup", "code": code})
    assert r.status_code == 200, r.text
    return r.json()


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def test_status(client):
    body = client.get("/api/status").json()
    assert body["status"] == "ok"
    assert "modules" not in body and "model" not in body


def test_signup_verify_and_profile(client):
    data = signup_and_login(client)
    assert data["patient"]["phone"] == "+919812345678"
    assert data["patient"]["language"] == "hi"
    assert data["patient"]["onboarding_completed"] is False
    me = client.get("/api/me", headers=auth(data["access_token"])).json()
    assert me["name"] == "Aman Preet"


def test_duplicate_signup_rejected(client):
    r = client.post("/api/auth/signup", json={"name": "Someone", "phone": "+91 98123 45678"})
    assert r.status_code == 409


def test_login_with_otp(client):
    r = client.post("/api/auth/send-otp", json={"phone": "09812345678", "purpose": "login"})
    assert r.status_code == 200
    code = r.json()["demo_otp"]
    r = client.post("/api/auth/verify-otp", json={"phone": "9812345678", "purpose": "login", "code": code})
    assert r.status_code == 200 and r.json()["access_token"]


def test_login_unknown_number(client):
    r = client.post("/api/auth/send-otp", json={"phone": "9000000001", "purpose": "login"})
    assert r.status_code == 404


def test_wrong_otp_and_attempt_limit(client):
    client.post("/api/auth/send-otp", json={"phone": "9812345678", "purpose": "login"})
    for _ in range(4):
        r = client.post("/api/auth/verify-otp", json={"phone": "9812345678", "purpose": "login", "code": "000000"})
        assert r.status_code in (400, 429)
    r = client.post("/api/auth/verify-otp", json={"phone": "9812345678", "purpose": "login", "code": "000000"})
    assert "Request a new OTP" in r.json()["detail"]


def test_invalid_phone(client):
    r = client.post("/api/auth/signup", json={"name": "X Y", "phone": "12345"})
    assert r.status_code == 422


def test_protected_routes_need_token(client):
    assert client.get("/api/me").status_code == 401
    assert client.get("/api/me", headers=auth("garbage")).status_code == 401


def test_onboarding_and_language(client):
    token = signup_and_login(client, phone="9876500001", name="Ravi Kumar")["access_token"]
    r = client.post("/api/me/onboarding", json={"completed": True}, headers=auth(token))
    assert r.json()["onboarding_completed"] is True
    r = client.patch("/api/me", json={"language": "pa"}, headers=auth(token))
    assert r.json()["language"] == "pa"
    status = client.get("/api/me/account-status", headers=auth(token)).json()
    assert status["completed"] == 3


def test_doctor_filters(client):
    all_docs = client.get("/api/doctors").json()
    cardio = client.get("/api/doctors", params={"department": "CARDIO"}).json()
    assert 0 < len(cardio) < len(all_docs)
    assert all(d["department"]["code"] == "CARDIO" for d in cardio)
    sunday = client.get("/api/doctors", params={"day": 6}).json()
    assert sunday and all("Sunday" in d["available_days"] for d in sunday)
    assert client.get("/api/doctors", params={"day": "funday"}).status_code == 422
    depts = client.get("/api/departments").json()
    assert sum(d["doctor_count"] for d in depts) == len(all_docs)


def test_model_details_not_exposed(client):
    assert client.get("/api/ml/model").status_code == 404
    assert client.get("/api/ml/model/confusion-matrix").status_code == 404


def test_prediction(client):
    token = signup_and_login(client, phone="9876500002", name="Neha Rani")["access_token"]
    r = client.post("/api/ml/predict", headers=auth(token),
                    json={"symptoms": ["chest_pain", "breathlessness", "sweating", "vomiting"]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["predictions"][0]["disease"] == "Heart attack"
    assert body["urgency_level"] == 1
    assert body["recommended_department_code"] == "CARDIO"


def test_prediction_requires_known_symptom(client):
    token = signup_and_login(client, phone="9876500003", name="Test Person")["access_token"]
    r = client.post("/api/ml/predict", headers=auth(token), json={"symptoms": ["flying"]})
    assert r.status_code == 422
