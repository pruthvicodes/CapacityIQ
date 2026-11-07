"""Service layer: one function per CapacityIQ module.

Both the FastAPI backend (api/main.py) and the Streamlit dashboard call these,
so the logic lives in one place. Every function returns plain, JSON-ready data.
Heavy artifacts (trained models, datasets) are loaded once and cached.
"""
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
load_dotenv(ROOT / ".env")

DEFAULT_BEDS = {"General": 15, "ICU": 6}
DEFAULT_STAFF = {"Day (07-15)": 20, "Evening (15-23)": 16, "Night (23-07)": 10}
BASE_PATIENTS = 30          # size of the admitted-patient batch to allocate

LABELS = {"age": "Age", "esi": "ESI triage level", "triage_vital_hr": "Heart rate",
          "triage_vital_sbp": "Systolic BP", "triage_vital_dbp": "Diastolic BP",
          "triage_vital_rr": "Resp. rate", "triage_vital_o2": "SpO2 %",
          "triage_vital_temp": "Temperature (F)", "gender": "Gender",
          "arrivalmode": "Arrival mode", "insurance_status": "Insurance",
          "arrivalhour_bin": "Arrival hour"}


# ---------- cached loaders ----------
@lru_cache(maxsize=1)
def _daily() -> pd.DataFrame:
    return pd.read_csv(DATA / "ed_daily.csv", parse_dates=["Date"])


@lru_cache(maxsize=1)
def _admissions() -> pd.DataFrame:
    return pd.read_csv(DATA / "ed_admissions.csv")


@lru_cache(maxsize=1)
def _forecast_bundle() -> dict:
    from forecasting.model import load_bundle
    return load_bundle(MODELS / "forecast_prophet.joblib")


@lru_cache(maxsize=1)
def _admission_bundle() -> dict:
    from admission.model import load_bundle
    return load_bundle(MODELS / "admission_logreg.joblib")


def health() -> dict:
    files = {"ed_daily.csv": (DATA / "ed_daily.csv").exists(),
             "ed_admissions.csv": (DATA / "ed_admissions.csv").exists(),
             "forecast_prophet.joblib": (MODELS / "forecast_prophet.joblib").exists(),
             "admission_logreg.joblib": (MODELS / "admission_logreg.joblib").exists()}
    return {"ok": all(files.values()), "files": files,
            "gemini_key_set": bool(os.getenv("GEMINI_API_KEY"))}


# ---------- Module 1: forecasting ----------
def forecast(history_days: int = 90, surge_pct: float = 0.0) -> dict:
    b = _forecast_bundle()
    hist = b["history"].tail(history_days)
    fc = b["forecast"].copy()
    k = 1 + surge_pct / 100
    for col in ("yhat", "yhat_lower", "yhat_upper"):
        fc[col] = fc[col] * k
    metrics = {m: (round(v, 2) if isinstance(v, float) else v) for m, v in b["metrics"].items()}
    return {
        "history": [{"date": d.strftime("%Y-%m-%d"), "arrivals": int(y)}
                    for d, y in zip(hist["ds"], hist["y"])],
        "forecast": [{"date": r.ds.strftime("%Y-%m-%d"), "yhat": round(r.yhat, 1),
                      "lower": round(r.yhat_lower, 1), "upper": round(r.yhat_upper, 1)}
                     for r in fc.itertuples()],
        "expected_daily": round(float(fc["yhat"].mean())),
        "metrics": metrics,
        "surge_pct": surge_pct,
    }


# ---------- Module 2 + 6a: admission + SHAP ----------
def admission_options() -> dict:
    df = _admissions()
    return {c: sorted(df[c].dropna().astype(str).unique().tolist())
            for c in ["gender", "arrivalmode", "insurance_status", "arrivalhour_bin"]}


def predict_admission(patient: dict) -> dict:
    from admission.model import CAT_FEATURES, NUM_FEATURES
    from explainability.shap_explain import explain, group_by_feature
    b = _admission_bundle()
    row = pd.DataFrame([{f: patient.get(f) for f in NUM_FEATURES + CAT_FEATURES}])
    for f in NUM_FEATURES:
        row[f] = pd.to_numeric(row[f], errors="coerce")
    proba = float(b["model"].predict_proba(row)[0, 1])
    expl = group_by_feature(explain(b["model"], b["X_test"].sample(500, random_state=0), row),
                            NUM_FEATURES, CAT_FEATURES)
    reasons = []
    for f, v in zip(expl.feature_names, expl.values[0]):
        val = patient.get(f)
        if val is None or (isinstance(val, float) and pd.isna(val)):
            shown = "missing"
        elif isinstance(val, float) and val.is_integer():
            shown = int(val)                      # JSON turns 65 into 65.0
        else:
            shown = val
        reasons.append({"feature": f"{LABELS[f]} = {shown}", "shap": round(float(v), 3),
                        "direction": "toward admission" if v > 0 else "toward discharge"})
    reasons.sort(key=lambda r: abs(r["shap"]), reverse=True)
    return {"probability": round(proba, 3), "reasons": reasons[:6],
            "model_auc": round(b["metrics"]["auc"], 3)}


@lru_cache(maxsize=1)
def global_importance(top: int = 8) -> list:
    from admission.model import CAT_FEATURES, NUM_FEATURES
    from explainability.shap_explain import explain, global_importance as gi, group_by_feature
    # The answer only changes when the model is retrained, so compute it once and
    # save it next to the model; later starts just read the file (instant).
    model_file = MODELS / "admission_logreg.joblib"
    cache = MODELS / "shap_importance.json"
    stamp = model_file.stat().st_mtime
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved.get("model_mtime") == stamp and saved.get("top") == top:
            return saved["importance"]
    b = _admission_bundle()
    X = b["X_test"]
    expl = group_by_feature(explain(b["model"], X.sample(500, random_state=0),
                                    X.sample(1500, random_state=1)), NUM_FEATURES, CAT_FEATURES)
    result = [{"feature": LABELS[r.feature], "importance": round(float(r.mean_abs_shap), 3)}
              for r in gi(expl, top).itertuples()]
    cache.write_text(json.dumps({"model_mtime": stamp, "top": top, "importance": result}))
    return result


# ---------- Module 3: allocation ----------
def allocation(bed_counts: dict = None, surge_pct: float = 0.0) -> dict:
    from allocation.allocator import allocate, build_bed_inventory, patients_from_admissions
    from analytics.utilization import bed_utilization
    beds = {k: int(v) for k, v in (bed_counts or DEFAULT_BEDS).items() if int(v) > 0}
    n = max(1, math.ceil(BASE_PATIENTS * (1 + surge_pct / 100)))
    patients = patients_from_admissions(_admissions(), n=n, random_state=42)
    assigned, unassigned = allocate(patients, build_bed_inventory(beds))
    util = bed_utilization(assigned, beds, unassigned)
    return {"patients": n,
            "assignments": assigned.to_dict("records"),
            "unassigned": unassigned.to_dict("records"),
            "utilization": util.to_dict("records")}


# ---------- Module 4: staffing ----------
def staffing(available: dict = None, surge_pct: float = 0.0,
             daily_volume: float = None) -> dict:
    from staffing.estimator import NURSE_PATIENT_RATIO, estimate_staffing
    available = available or DEFAULT_STAFF
    base = daily_volume or forecast()["expected_daily"]
    scenarios = [("baseline", base)]
    if surge_pct:
        scenarios.append((f"+{surge_pct:g}% surge", base * (1 + surge_pct / 100)))
    rows = []
    for label, vol in scenarios:
        rows += estimate_staffing(vol, available).assign(scenario=label).to_dict("records")
    return {"ratio": NURSE_PATIENT_RATIO, "daily_volume": round(base), "rows": rows}


# ---------- Module 5: analytics ----------
def analytics() -> dict:
    from analytics.utilization import build_database, run_query
    db = DATA / "capacityiq.db"
    daily = _daily()
    build_database(db, daily.assign(Date=daily["Date"].dt.strftime("%Y-%m-%d")))
    monthly = run_query(db, """SELECT CAST(Month AS INTEGER) AS month,
                               ROUND(AVG(Arrivals),1) AS avg_arrivals
                               FROM ed_daily GROUP BY month ORDER BY month""")
    yearly = run_query(db, """SELECT CAST(Year AS INTEGER) AS year, COUNT(*) AS days,
                              ROUND(AVG(Arrivals),1) AS avg_arrivals, MAX(Arrivals) AS peak_day
                              FROM ed_daily GROUP BY year ORDER BY year""")
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday = (daily.assign(dow=daily["Date"].dt.day_name())
               .groupby("dow")["Arrivals"].mean().round(1).reindex(order))
    return {"monthly": monthly.to_dict("records"), "yearly": yearly.to_dict("records"),
            "weekday": [{"day": d, "avg_arrivals": float(v)} for d, v in weekday.items()]}


# ---------- Module 6b: briefing ----------
def briefing(bed_counts: dict = None, available: dict = None, surge_pct: float = 20.0,
             use_llm: bool = True) -> dict:
    from llm.briefing import generate_briefing, template_briefing
    fc = forecast(surge_pct=0)
    alloc = allocation(bed_counts, surge_pct)
    staff = staffing(available, surge_pct, fc["expected_daily"])
    scen = staff["rows"][-1]["scenario"]
    facts = {
        "expected_daily_arrivals": fc["expected_daily"],
        "forecast_mape_pct": round(fc["metrics"]["mape"], 1),
        "admission_auc": round(_admission_bundle()["metrics"]["auc"], 2),
        "beds": [{k: u[k] for k in ("bed_type", "used", "capacity", "unmet")}
                 for u in alloc["utilization"]],
        "staffing": [{"scenario": r["scenario"], "shift": r["shift"].split(" ")[0],
                      "required": r["required_nurses"], "available": r["available_nurses"],
                      "status": r["status"], "gap": r["gap"]}
                     for r in staff["rows"] if r["scenario"] == scen],
        "total_unmet": len(alloc["unassigned"]),
    }
    if not use_llm:
        return {"text": template_briefing(facts), "source": "template",
                "unverified": [], "error": None, "facts": facts}
    # retries=0: if a model is busy, go straight to the backup model instead of waiting
    return {**generate_briefing(facts, retries=0), "facts": facts}
