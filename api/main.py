"""CapacityIQ FastAPI backend.

Exposes every module as a JSON endpoint by wrapping src/services.py.
Run from the project root:
    .venv\\Scripts\\python.exe -m uvicorn api.main:app --reload
Interactive API docs: http://127.0.0.1:8000/docs
"""
import sys
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import services  # noqa: E402

app = FastAPI(title="CapacityIQ API",
              description="ED operations decision support: forecasting, admission, "
                          "allocation, staffing, analytics, explanations and briefing.",
              version="1.0")


class Patient(BaseModel):
    age: float = Field(ge=0, le=120)
    esi: int = Field(ge=1, le=5, description="Triage level, 1 = most urgent")
    gender: str
    arrivalmode: str
    insurance_status: str
    arrivalhour_bin: str
    triage_vital_hr: Optional[float] = None
    triage_vital_sbp: Optional[float] = None
    triage_vital_dbp: Optional[float] = None
    triage_vital_rr: Optional[float] = None
    triage_vital_o2: Optional[float] = None
    triage_vital_temp: Optional[float] = None


class Scenario(BaseModel):
    bed_counts: Optional[Dict[str, int]] = None
    available: Optional[Dict[str, int]] = None
    surge_pct: float = Field(0.0, ge=0, le=200)
    use_llm: bool = True


@app.get("/health")
def health():
    return services.health()


@app.get("/forecast")
def forecast(history_days: int = 90, surge_pct: float = 0.0):
    return services.forecast(history_days, surge_pct)


@app.get("/admission/options")
def admission_options():
    return services.admission_options()


@app.post("/admission/predict")
def predict(patient: Patient):
    try:
        return services.predict_admission(patient.model_dump())
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/admission/importance")
def importance():
    return services.global_importance()


@app.post("/allocation")
def allocation(s: Scenario):
    return services.allocation(s.bed_counts, s.surge_pct)


@app.post("/staffing")
def staffing(s: Scenario):
    return services.staffing(s.available, s.surge_pct)


@app.get("/analytics")
def analytics():
    return services.analytics()


@app.post("/briefing")
def briefing(s: Scenario):
    return services.briefing(s.bed_counts, s.available, s.surge_pct, s.use_llm)
