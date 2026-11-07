"""Module 6a: SHAP explanations for the Module 2 admission model.

Uses shap.LinearExplainer on the Logistic Regression inside the trained pipeline.
SHAP values are in log-odds units: positive pushes a patient toward admission,
negative toward discharge. Summing a patient's values plus the base value gives
the model's log-odds for that patient.
"""
import numpy as np
import pandas as pd
import shap


def _clean(names):
    return [n.split("__", 1)[-1] for n in names]


def explain(model, X_background: pd.DataFrame, X_explain: pd.DataFrame):
    """Return a shap.Explanation for X_explain (rows = patients, cols = model features)."""
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    bg, ex = pre.transform(X_background), pre.transform(X_explain)
    if hasattr(bg, "toarray"):
        bg, ex = bg.toarray(), ex.toarray()
    explainer = shap.LinearExplainer(clf, bg)
    values = explainer.shap_values(ex)
    return shap.Explanation(values=values,
                            base_values=np.full(len(ex), explainer.expected_value),
                            data=ex,
                            feature_names=_clean(pre.get_feature_names_out()))


def global_importance(expl, top: int = 10) -> pd.DataFrame:
    """Mean |SHAP| per feature across patients = overall importance."""
    imp = np.abs(expl.values).mean(axis=0)
    return (pd.DataFrame({"feature": expl.feature_names, "mean_abs_shap": imp})
              .sort_values("mean_abs_shap", ascending=False).head(top)
              .reset_index(drop=True))


def patient_reasons(expl, i: int, top: int = 5) -> pd.DataFrame:
    """Top features pushing one patient's prediction up or down."""
    v = expl.values[i]
    df = pd.DataFrame({"feature": expl.feature_names, "shap": v})
    df["direction"] = np.where(df["shap"] > 0, "toward admission", "toward discharge")
    return df.reindex(df["shap"].abs().sort_values(ascending=False).index).head(top).reset_index(drop=True)


def group_by_feature(expl, num_features, cat_features):
    """Sum one-hot SHAP columns back into their original feature.

    'insurance_status_Commercial', 'insurance_status_Medicaid', ... -> 'insurance_status'.
    Valid because SHAP values are additive, so the total per patient is unchanged.
    """
    groups = {}
    for i, name in enumerate(expl.feature_names):
        if name in num_features:
            key = name
        else:
            key = next(c for c in cat_features if name.startswith(c + "_"))
        groups.setdefault(key, []).append(i)
    values = np.column_stack([expl.values[:, idx].sum(axis=1) for idx in groups.values()])
    return shap.Explanation(values=values, base_values=expl.base_values,
                            feature_names=list(groups))
