# CapacityIQ

**An AI-powered decision-support system for Emergency Department (ED) demand forecasting and resource management.**

CapacityIQ brings patient-arrival forecasting, admission prediction, bed and staff allocation, utilization analytics, model explainability and plain-language operational briefings into **one connected workflow**, served through a FastAPI backend and an interactive Streamlit dashboard with what-if analysis.

> Academic decision-support prototype. It supports human planners; it does not make clinical decisions. See the disclaimer below.

> 👥 **Team project** — developed by a four-member final-year team at Dr. D. Y. Patil Institute of Engineering, Management and Research, Pune. Full credits in [Authors](#authors).

---

## What it does

CapacityIQ is organised as **seven functional modules**, each answering one planning question:

| # | Module | What it does | Core method |
|---|--------|--------------|-------------|
| 1 | **Patient-volume forecasting** | Forecasts daily ED arrivals for the coming days | Prophet (with SARIMA comparison) |
| 2 | **Admission prediction** | Estimates the probability an arriving patient needs inpatient care, from triage-time features only | Logistic Regression pipeline |
| 3 | **Bed & resource allocation** | Assigns patients to beds by urgency, need and availability; flags unmet requirements | Rule-based greedy allocator |
| 4 | **Staffing estimation** | Compares expected workload against available staff per shift | Workload / nurse-ratio model |
| 5 | **Utilization analytics** | Monthly / yearly / weekday arrival patterns and bed utilization | pandas + SQLite queries |
| 6 | **Explainability & briefing** | SHAP explanations for admission estimates + a plain-language operational summary | SHAP + LLM (Google Gemini) |
| 7 | **Dashboard & what-if** | One interface tying every output together, with surge scenario comparison | Streamlit + Plotly |

Key design principles: keep each estimate's **meaning and assumptions visible**, separate **recorded facts from predictions**, and keep a **human in the loop** for every decision.

---

## Architecture

```
          ┌──────────────────────────────────────────────┐
          │   Streamlit dashboard  (dashboard/, Plotly)  │   ← user interface + what-if
          └───────────────────────┬──────────────────────┘
                                  │  HTTP (falls back to direct calls)
          ┌───────────────────────▼──────────────────────┐
          │        FastAPI backend  (api/main.py)         │   ← JSON endpoints
          └───────────────────────┬──────────────────────┘
                                  │
          ┌───────────────────────▼──────────────────────┐
          │     Service layer  (src/services.py)          │   ← one function per module
          │  forecasting · admission · allocation ·       │
          │  staffing · analytics · explainability · llm  │
          └───────────────────────┬──────────────────────┘
                                  │
          ┌───────────────────────▼──────────────────────┐
          │   Data (data/)  +  trained models (models/)   │   ← CSV / SQLite + joblib
          └──────────────────────────────────────────────┘
```

The **service layer** (`src/services.py`) holds all the logic, so the API and the dashboard call the exact same functions — no duplicated behaviour.

---

## Tech stack

- **Language:** Python
- **ML / data:** pandas, NumPy, scikit-learn, Prophet, statsmodels, SHAP
- **Backend / API:** FastAPI, Uvicorn
- **Dashboard:** Streamlit, Plotly
- **LLM briefing:** Google Gemini (`google-genai`)
- **Storage:** CSV + SQLite; models cached as `joblib`
- **Testing:** pytest

---

## Project structure

```
CapacityQ/
├── api/                 FastAPI backend (main.py)
├── dashboard/           Streamlit app (app.py) + API client (client.py)
├── src/                 analytical modules (one package per module)
│   ├── forecasting/     Prophet/SARIMA data prep + model
│   ├── admission/       triage-feature prep + logistic-regression model
│   ├── allocation/      rule-based bed allocator
│   ├── staffing/        shift staffing estimator
│   ├── analytics/       utilization queries (SQLite)
│   ├── explainability/  SHAP explanations
│   ├── llm/             LLM operational briefing
│   └── services.py      service layer called by API + dashboard
├── notebooks/           10 notebooks (EDA -> model -> each module)
├── models/              trained artifacts (git-ignored; regenerate locally)
├── data/                raw + processed data (git-ignored)
├── tests/               pytest suite
├── requirements.txt
├── environment.yml
└── .env.example         template for API keys
```

---

## Getting started

### 1. Prerequisites
- Python 3.11+
- ~8 GB RAM for the admission data-prep step (loads a large raw dataset once)

### 2. Clone and set up the environment
```bash
git clone <your-repo-url>
cd CapacityQ

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure API keys (only needed for the LLM briefing)
```bash
cp .env.example .env
# then edit .env and add your GEMINI_API_KEY
```
Everything except Module 6's LLM briefing works without a key (the briefing falls back to a template summary).

### 4. Prepare data and train models
```bash
# Module 1: downloads the Iowa ED dataset and builds the daily series
python src/forecasting/make_dataset.py
python src/forecasting/model.py

# Module 2: download the raw Yale ED dataset (~100 MB), then build triage features
curl -L -o data/raw/yale_5v_cleandf.RData https://raw.githubusercontent.com/yaleemmlc/admissionprediction/master/Results/5v_cleandf.RData
python src/admission/make_dataset.py
python src/admission/model.py
```

### 5. Run it
```bash
# API  ->  http://127.0.0.1:8000/docs
python -m uvicorn api.main:app --reload

# Dashboard  ->  opens in your browser
python -m streamlit run dashboard/app.py
```

### 6. Run the tests
```bash
pytest
```

---

## API endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET  | `/health` | Data/model readiness + whether an LLM key is set |
| GET  | `/forecast` | Arrival forecast (`history_days`, `surge_pct`) |
| GET  | `/admission/options` | Valid categorical values for the admission form |
| POST | `/admission/predict` | Admission probability + top SHAP reasons for one patient |
| GET  | `/admission/importance` | Global SHAP feature importance |
| POST | `/allocation` | Bed/resource assignment for a patient batch |
| POST | `/staffing` | Required vs available staff per shift |
| GET  | `/analytics` | Monthly / yearly / weekday utilization |
| POST | `/briefing` | Plain-language operational briefing (LLM or template) |

Interactive docs are auto-generated at `/docs` when the API is running.

---

## Data & ethics

- **Forecasting data:** University of Iowa Hospital ED hourly arrivals (2013–2018), from the `fastTS` R package (GPL >= 3).
- **Admission data:** Yale ED dataset (Hong, Haimovich & Taylor, *PLoS ONE*, 2018) — **triage-time features only**, to avoid label leakage.
- All data is public and de-identified. Trained models and raw/processed data are **git-ignored** and regenerated locally.
- **Secrets** (`.env`) are git-ignored; only `.env.example` (empty placeholders) is committed.

> **Disclaimer:** CapacityIQ is an academic prototype for decision support. It is **not a medical device** and must not be used for diagnosis, treatment or autonomous clinical decisions. Final decisions always rest with hospital staff.

---

## Authors

Final-year project, Department of Artificial Intelligence & Data Science, Dr. D. Y. Patil Institute of Engineering, Management and Research, Akurdi, Pune.

- Prithviraj Shahaji Chavan
- Sneha Sanjay Wagh
- Priyanka Rajesh Bhangale
- Akash Dattu Goje

*Guidance:* Ms. Surbhi Pagar, Mrs. Mital Kadu.

A review paper describing the system design accompanies this project.
