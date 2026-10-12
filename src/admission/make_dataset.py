"""Module 2 data prep: triage-time features + admission label.

Source: Yale ED dataset (yaleemmlc/admissionprediction; Hong, Haimovich & Taylor,
2018, PLoS ONE 13(7):e0201016). Cite the paper; license not stated on the repo.

We keep ONLY features known at triage (no in-ED labs/meds/vital summaries) to avoid
label leakage. Loading the raw .RData needs ~8 GB RAM; we do it once and save a small CSV.

Run:
    .venv\\Scripts\\python.exe src\\admission\\make_dataset.py
"""
from pathlib import Path
import pandas as pd
import pyreadr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW = PROJECT_ROOT / "data" / "raw" / "yale_5v_cleandf.RData"
OUT = PROJECT_ROOT / "data" / "processed" / "ed_admissions.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

TRIAGE_FEATURES = [
    "age", "esi", "gender", "arrivalmode", "insurance_status", "arrivalhour_bin",
    "triage_vital_hr", "triage_vital_sbp", "triage_vital_dbp",
    "triage_vital_rr", "triage_vital_o2", "triage_vital_temp",
]


def main():
    print("Loading raw Yale .RData (~8 GB RAM, ~1 min)...")
    r = pyreadr.read_r(str(RAW))
    df = r[list(r.keys())[0]]

    out = df[TRIAGE_FEATURES].copy()
    out["esi"] = pd.to_numeric(out["esi"], errors="coerce")   # '3' -> 3.0
    out["admitted"] = (df["disposition"] == "Admit").astype(int)

    out.to_csv(OUT, index=False)
    print("saved:", OUT)
    print("shape:", out.shape)
    print("admission rate: %.1f%%" % (out["admitted"].mean() * 100))


if __name__ == "__main__":
    main()
