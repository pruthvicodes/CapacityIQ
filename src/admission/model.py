"""Module 2 model: build, train, save and load the admission-prediction pipeline.

Same pipeline as notebooks/05 (impute + scale / impute + one-hot -> Logistic Regression),
moved here so other modules (SHAP in Module 6, the dashboard in Module 7) can reuse the
trained model instead of retraining it.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_FEATURES = ["age", "esi", "triage_vital_hr", "triage_vital_sbp", "triage_vital_dbp",
                "triage_vital_rr", "triage_vital_o2", "triage_vital_temp"]
CAT_FEATURES = ["gender", "arrivalmode", "insurance_status", "arrivalhour_bin"]
TARGET = "admitted"


def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUM_FEATURES),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT_FEATURES),
    ])
    return Pipeline([("pre", preprocess), ("clf", LogisticRegression(max_iter=1000))])


def train_and_save(df: pd.DataFrame, path) -> dict:
    """Train on a stratified 80% split, evaluate on 20%, save model + test split."""
    X, y = df[NUM_FEATURES + CAT_FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    model = build_pipeline().fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {"auc": roc_auc_score(y_test, proba),
               "f1": f1_score(y_test, (proba >= 0.5).astype(int))}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "X_test": X_test, "y_test": y_test, "metrics": metrics}, path)
    return metrics


def load_bundle(path) -> dict:
    """Load {'model', 'X_test', 'y_test', 'metrics'} saved by train_and_save."""
    return joblib.load(path)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    data = pd.read_csv(root / "data" / "processed" / "ed_admissions.csv")
    m = train_and_save(data, root / "models" / "admission_logreg.joblib")
    print(f"saved models/admission_logreg.joblib | AUC {m['auc']:.3f} | F1 {m['f1']:.3f}")
