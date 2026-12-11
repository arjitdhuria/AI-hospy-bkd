"""API tests for Modules 02-03. Run from the backend folder:  python -m pytest -q

Maps calls are monkey-patched so the tests run offline.
"""
import pytest
from fastapi.testclient import TestClient

from app import geo
from app.main import app
from tests.test_ai import make_pdf

FAKE_HOSPITALS = {"source": "test", "places": [
    {"id": "h1", "name": "City Hospital", "address": "Mall Road", "phone": "0161-000000", "lat": 30.91, "lng": 75.86,
     "distance_km": 1.2, "directions": "https://maps.example/1", "view": "https://maps.example/1"}]}


@pytest.fixture(scope="module")
def client():
    geo.nearby_hospitals = lambda *a, **k: FAKE_HOSPITALS
    geo.nearby_doctors = lambda *a, **k: FAKE_HOSPITALS
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def token(client):
    r = client.post("/api/auth/signup", json={"name": "Simran Kaur", "phone": "9811100001", "language": "en"})
    code = r.json()["demo_otp"]
    r = client.post("/api/auth/verify-otp", json={"phone": "9811100001", "purpose": "signup", "code": code})
    return r.json()["access_token"]


def h(token):
    return {"Authorization": f"Bearer {token}"}


def test_assistant_needs_login(client):
    assert client.post("/api/assistant/message", json={"text": "fever"}).status_code == 401
    assert client.get("/api/history").status_code == 401


def test_follow_up_flow_and_history(client, token):
    r = client.post("/api/assistant/message", headers=h(token), json={"text": "I have itching and skin rash"})
    assert r.status_code == 200, r.text
    body = r.json()
    cid = body["conversation_id"]
    assert body["reply"]["kind"] == "question" and body["reply"]["input"] == "onset_severity"
    r = client.post("/api/assistant/follow-up", headers=h(token),
                    json={"conversation_id": cid, "onset_days": 7, "severity": 3, "display": "1 week, mild"})
    reply = r.json()["reply"]
    if reply["kind"] == "question":
        r = client.post("/api/assistant/follow-up", headers=h(token), json={"conversation_id": cid, "none": True})
        reply = r.json()["reply"]
    assert reply["kind"] == "result"
    assert reply["triage"]["department_code"] == "DERM" and reply["doctors"]
    hist = client.get("/api/history", headers=h(token)).json()
    assert hist[0]["conversation_id"] == cid and hist[0]["triage_level"] in (3, 4, 5)
    conv = client.get(f"/api/assistant/conversations/{cid}", headers=h(token)).json()
    assert [m["role"] for m in conv["messages"]][:2] == ["user", "assistant"]


def test_pii_not_stored(client, token):
    r = client.post("/api/assistant/message", headers=h(token),
                    json={"text": "I am Simran Kaur, my number is 9811100001, fever since 2 days"})
    cid = r.json()["conversation_id"]
    conv = client.get(f"/api/assistant/conversations/{cid}", headers=h(token)).json()
    stored = conv["messages"][0]["content"]
    assert "Simran" not in stored and "9811100001" not in stored


def test_red_flag_creates_emergency_event(client, token):
    r = client.post("/api/assistant/message", headers=h(token),
                    json={"text": "my father has chest pain and shortness of breath"})
    reply = r.json()["reply"]
    assert reply["kind"] == "emergency" and reply["triage"]["trigger_source"] == "rule_engine"
    event_id = reply["emergency_event_id"]
    assert event_id
    r = client.post("/api/emergency/sos", headers=h(token), json={"event_id": event_id, "lat": 30.90, "lng": 75.85})
    ev = r.json()
    assert ev["status"] == "active" and ev["hospital"]["name"] == "City Hospital"
    assert ev["ambulance"]["mode"] == "simulated" and ev["ambulance"]["status"] == "assigned"
    amb = client.get(f"/api/emergency/ambulance/{event_id}", headers=h(token)).json()
    assert "location" in amb and "eta_seconds" in amb
    assert client.get("/api/emergency/active", headers=h(token)).json()["id"] == event_id
    r = client.post(f"/api/emergency/{event_id}/resolve", headers=h(token), json={"status": "resolved"})
    assert r.json()["status"] == "resolved"
    assert client.get("/api/emergency/active", headers=h(token)).json() is None


def test_manual_sos_without_location(client, token):
    ev = client.post("/api/emergency/sos", headers=h(token), json={}).json()
    assert ev["trigger_source"] == "manual_sos" and ev["ambulance"]["status"] == "call_only"


def test_upload_pdf_report(client, token):
    pdf = make_pdf(["Patient Name: Simran Kaur", "Haemoglobin 8.1 g/dL", "Platelet count 150000"])
    r = client.post("/api/assistant/upload", headers=h(token), files={"file": ("cbc.pdf", pdf, "application/pdf")})
    assert r.status_code == 200, r.text
    rep = r.json()["reply"]["report"]
    assert any(f["key"] == "hb" and f["status"] == "low" for f in rep["findings"])
    assert "Simran" not in rep["masked_text"] and rep["pii_masked"] >= 1


def test_upload_rejections(client, token):
    pdf = make_pdf(["x"])
    r = client.post("/api/assistant/upload", headers=h(token), files={"file": ("photo.jpg", pdf, "image/jpeg")})
    assert r.status_code == 422 and "does not match" in r.json()["detail"]
    big = b"a" * (5 * 1024 * 1024 + 10)
    r = client.post("/api/assistant/upload", headers=h(token), files={"file": ("big.txt", big, "text/plain")})
    assert r.status_code == 422
    r = client.post("/api/assistant/upload", headers=h(token), files={"file": ("x.png", b"\x89PNG....", "image/png")})
    assert r.status_code == 422


def test_disease_question(client, token):
    r = client.post("/api/assistant/message", headers=h(token), json={"text": "what is the treatment of malaria?"})
    reply = r.json()["reply"]
    assert reply["kind"] == "info" and reply["info"]["name"] == "Malaria"


def test_maps_endpoints(client, token):
    r = client.get("/api/emergency/hospitals", headers=h(token), params={"lat": 30.9, "lng": 75.85})
    assert r.json()["places"][0]["name"] == "City Hospital"
    r = client.get("/api/places/doctors", headers=h(token), params={"lat": 30.9, "lng": 75.85, "department": "derm"})
    assert r.status_code == 200 and r.json()["department"] == "DERM"
    r = client.get("/api/places/doctors", headers=h(token), params={"lat": 30.9, "lng": 75.85, "department": "XYZ"})
    assert r.status_code == 422
    assert client.get("/api/emergency/first-aid").json()


def test_other_patients_cannot_read_conversation(client, token):
    cid = client.post("/api/assistant/message", headers=h(token), json={"text": "cough"}).json()["conversation_id"]
    r = client.post("/api/auth/signup", json={"name": "Other Person", "phone": "9811100002"})
    code = r.json()["demo_otp"]
    other = client.post("/api/auth/verify-otp",
                        json={"phone": "9811100002", "purpose": "signup", "code": code}).json()["access_token"]
    assert client.get(f"/api/assistant/conversations/{cid}", headers=h(other)).status_code == 404
    assert client.post("/api/assistant/follow-up", headers=h(other),
                       json={"conversation_id": cid, "none": True}).status_code == 404
