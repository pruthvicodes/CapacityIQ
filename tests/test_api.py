"""Tests for the FastAPI backend (Module 7)."""
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)
PATIENT = {"age": 78, "esi": 2, "gender": "Male", "arrivalmode": "ambulance",
           "insurance_status": "Medicare", "arrivalhour_bin": "11-14",
           "triage_vital_hr": 104, "triage_vital_o2": 93}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_forecast_surge_scales_up():
    base = client.get("/forecast").json()["expected_daily"]
    surge = client.get("/forecast", params={"surge_pct": 20}).json()["expected_daily"]
    assert surge > base


def test_predict_returns_probability_and_reasons():
    out = client.post("/admission/predict", json=PATIENT).json()
    assert 0 <= out["probability"] <= 1 and len(out["reasons"]) > 0


def test_invalid_patient_rejected():
    assert client.post("/admission/predict", json={**PATIENT, "esi": 9}).status_code == 422


def test_allocation_and_staffing():
    a = client.post("/allocation", json={"bed_counts": {"General": 15, "ICU": 6}}).json()
    assert len(a["assignments"]) + len(a["unassigned"]) == a["patients"]
    s = client.post("/staffing", json={"surge_pct": 20}).json()
    assert {r["scenario"] for r in s["rows"]} == {"baseline", "+20% surge"}


def test_briefing_template_mode():
    b = client.post("/briefing", json={"use_llm": False}).json()
    assert b["source"] == "template" and b["unverified"] == []
