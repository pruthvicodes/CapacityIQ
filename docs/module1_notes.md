# Module 1 — ED Patient Volume Forecasting (Study & Viva Notes)

Plain-language notes so you can understand and defend this module later.
Read top to bottom; each section is short on purpose.

---

## 1. What this module does (one line)
Forecast **how many patients will arrive at the ED each day** for the next few days/weeks,
so administrators can plan beds and staff *before* a surge.

## 2. The data we used
- **Dataset:** University of Iowa Hospital ED, hourly arrivals **2013–2018** (~4.7 years).
- **Source:** the `fastTS` R package from CRAN (dataset name `uihc_ed_arrivals`). License **GPL ≥ 3** (we must cite it).
- **How we got it:** `src/forecasting/make_dataset.py` downloads it, converts from R format
  (`pyreadr`), and **aggregates hourly → daily** (sum arrivals per day).
- **Why daily?** Module 1 forecasts *daily* volume, so 24 hourly rows become 1 daily row.
- **Key columns:** `Date`, `Arrivals` (target), `temp` (daily avg temperature), `is_holiday`.

## 3. What we found in the data (EDA — Notebook 01)
- **Monday is busiest** (~171/day) vs ~154–160 other days → **weekly pattern**.
- **Aug–Sep busiest, Dec–Jan quietest** → **yearly pattern** (note: NOT the textbook winter-flu peak — be honest about this).
- **Holidays have ~24 fewer patients/day** (135 vs 159).
- **0 missing days** — the series is clean and continuous (good for forecasting).

## 4. The models we built
| Model | Role | Notebook |
|---|---|---|
| **Prophet** (baseline) | Primary forecaster | 02 |
| **Prophet + regressors** (`temp`, `is_holiday`) | Test if weather/holidays help | 03 |
| **SARIMA** | Classical comparison baseline | 04 |

### Key concepts
- **Time series:** data in time order; **order matters**, so we **never shuffle**.
- **Chronological train/test split:** train on older data, test on the **last 90 days**.
  Shuffling would leak the future and give fake-good scores.
- **Prophet:** splits a series into **trend + weekly + yearly seasonality + holidays**, and can
  take extra **regressors**. Needs columns named exactly `ds` (date) and `y` (value).
- **SARIMA `(p,d,q)(P,D,Q)s`:** classical model. AR (past values) + differencing (removes trend
  → *stationarity*) + MA (past errors), with a seasonal version; we used `s=7` (weekly).

## 5. The results (your headline numbers)
Scored on the last 90 days (lower = better):

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Prophet baseline | 11.11 | 14.30 | 7.32% |
| Prophet + regressors | 11.16 | 14.18 | 7.41% |
| SARIMA (weekly) | 15.80 | 18.47 | 9.82% |

- **Prophet wins.** SARIMA is ~42% worse on MAE.
- **Why Prophet wins:** it models **weekly AND yearly** seasonality; SARIMA practically captures
  only one seasonal period (weekly), so it misses the yearly cycle.
- **Regressors barely helped.** Honest reasons: `temp` overlaps with the yearly seasonality
  Prophet already models, and there were very few holidays in the 90-day test window.

### Metrics, in plain words
- **MAE** = average miss size, in patients/day (easiest to explain).
- **RMSE** = like MAE but punishes big misses more.
- **MAPE** = the miss as a **%** of actual (unit-free).

## 6. Honesty notes (examiners respect these)
- This is **synthetic-free, real public data**, but from **Iowa, USA** — so temperatures/holidays
  are American. We did not mix in Indian holidays.
- `temp` unit is **not stated** in the dataset docs; values suggest Fahrenheit (unverified).
- Adding weather/holidays didn't improve daily-total accuracy here. This **does not contradict**
  our primary paper, which used a *different hospital*, an *Attention Neural Network*, and *hourly*
  data. Reporting an honest small/null effect is good science.

## 7. Likely viva questions (with answers)
- **Q: Why Prophet and not deep learning?**
  A: It's interpretable, handles multiple seasonalities and regressors, and the project scope is
  classical ML/data science, not deep learning.
- **Q: Why compare against SARIMA?**
  A: SARIMA is the classical academic benchmark; beating it justifies choosing Prophet.
- **Q: Why not shuffle the train/test split?**
  A: Time series have order/memory; shuffling leaks future info and inflates scores.
- **Q: Did the exogenous variables help?**
  A: Not much on daily totals here — `temp` overlaps Prophet's yearly seasonality and the test
  window had few holidays. We report the honest result.
- **Q: How would you forecast with weather in production?**
  A: `is_holiday` is known from the calendar; `temp` would come from a **weather forecast**, not
  actuals.

## 8. Optional next rigor
- **Prophet cross-validation:** test over many rolling windows instead of one 90-day slice →
  more trustworthy metrics (the "paper-level" step).

---
*Files:* `src/forecasting/make_dataset.py`, `notebooks/01`–`04`. Data lives in `data/` (git-ignored; regenerate by running `make_dataset.py`).
