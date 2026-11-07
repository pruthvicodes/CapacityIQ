"""Module 1 model: evaluate Prophet on a 90-day holdout, then refit on all data and
forecast ahead. Saved once to models/forecast_prophet.joblib so the dashboard can
show forecasts instantly instead of refitting Prophet on every page load.
"""
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from prophet import Prophet

logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


def _fit(df):
    return Prophet().fit(df)


def train_and_save(daily: pd.DataFrame, path, horizon: int = 14, test_days: int = 90) -> dict:
    hist = daily[["Date", "Arrivals"]].rename(columns={"Date": "ds", "Arrivals": "y"})
    hist["ds"] = pd.to_datetime(hist["ds"])

    split = hist["ds"].max() - pd.Timedelta(days=test_days)
    train, test = hist[hist["ds"] <= split], hist[hist["ds"] > split]
    m = _fit(train)
    pred = m.predict(test[["ds"]])["yhat"].to_numpy()
    y = test["y"].to_numpy()
    metrics = {"mae": float(np.mean(np.abs(y - pred))),
               "mape": float(np.mean(np.abs((y - pred) / y)) * 100),
               "test_days": test_days}

    full = _fit(hist)
    fut = full.make_future_dataframe(periods=horizon, freq="D")
    fc = full.predict(fut)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    fc = fc[fc["ds"] > hist["ds"].max()].reset_index(drop=True)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"history": hist, "forecast": fc, "metrics": metrics, "horizon": horizon}, path)
    return metrics


def load_bundle(path) -> dict:
    return joblib.load(path)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    daily = pd.read_csv(root / "data" / "processed" / "ed_daily.csv")
    m = train_and_save(daily, root / "models" / "forecast_prophet.joblib")
    print(f"saved models/forecast_prophet.joblib | MAE {m['mae']:.1f} | MAPE {m['mape']:.1f}%")
