"""Module 4: Staff Shift Demand Estimator (simple rule-based).

Turns a forecasted daily patient volume into a required number of nurses per shift,
using a published nurse-to-patient ratio, then compares with available staff to flag
shortages or surpluses. No heavy model is used; all mappings are stated assumptions.
"""
import math
import pandas as pd

# Stated assumptions (documented in the report):
NURSE_PATIENT_RATIO = 4  # ~1 nurse per 4 ED patients (published ED staffing guideline)
SHIFT_FRACTIONS = {      # how a day's volume splits across shifts (Day busiest)
    "Day (07-15)": 0.45,
    "Evening (15-23)": 0.35,
    "Night (23-07)": 0.20,
}


def estimate_staffing(daily_volume: float,
                      available_staff: dict,
                      ratio: int = NURSE_PATIENT_RATIO,
                      shift_fractions: dict = SHIFT_FRACTIONS) -> pd.DataFrame:
    """Return per-shift patients, required nurses, availability, gap and status."""
    rows = []
    for shift, frac in shift_fractions.items():
        patients = round(daily_volume * frac)
        required = math.ceil(patients / ratio)
        available = available_staff.get(shift, 0)
        gap = available - required
        rows.append({
            "shift": shift,
            "patients": patients,
            "required_nurses": required,
            "available_nurses": available,
            "gap": gap,
            "status": "shortage" if gap < 0 else "ok",
        })
    return pd.DataFrame(rows)
