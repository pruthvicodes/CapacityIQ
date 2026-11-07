"""Dashboard -> backend client.

Calls the FastAPI backend over HTTP (JSON). If the API is not running, it falls
back to calling the same service functions directly, so the dashboard always works.
"""
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import services  # noqa: E402

API_URL = os.getenv("CAPACITYIQ_API_URL", "http://127.0.0.1:8000")


def api_online() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=1.5).ok
    except requests.RequestException:
        return False


def _call(method, path, direct, json=None, params=None):
    try:
        r = requests.request(method, f"{API_URL}{path}", json=json, params=params, timeout=60)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return direct()


def forecast(surge_pct, history_days=90):
    return _call("GET", "/forecast", lambda: services.forecast(history_days, surge_pct),
                 params={"history_days": history_days, "surge_pct": surge_pct})


def admission_options():
    return _call("GET", "/admission/options", services.admission_options)


def predict_admission(patient):
    return _call("POST", "/admission/predict",
                 lambda: services.predict_admission(patient), json=patient)


def importance():
    return _call("GET", "/admission/importance", services.global_importance)


def allocation(bed_counts, surge_pct):
    body = {"bed_counts": bed_counts, "surge_pct": surge_pct}
    return _call("POST", "/allocation", lambda: services.allocation(bed_counts, surge_pct), json=body)


def staffing(available, surge_pct):
    body = {"available": available, "surge_pct": surge_pct}
    return _call("POST", "/staffing", lambda: services.staffing(available, surge_pct), json=body)


def analytics():
    return _call("GET", "/analytics", services.analytics)


def briefing(bed_counts, available, surge_pct, use_llm=True):
    body = {"bed_counts": bed_counts, "available": available,
            "surge_pct": surge_pct, "use_llm": use_llm}
    return _call("POST", "/briefing",
                 lambda: services.briefing(bed_counts, available, surge_pct, use_llm), json=body)
