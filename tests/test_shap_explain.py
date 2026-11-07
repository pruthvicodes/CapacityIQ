"""Tests for Module 6a SHAP explanations (uses a tiny synthetic model)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from admission.model import CAT_FEATURES, NUM_FEATURES, build_pipeline
from explainability.shap_explain import explain, global_importance, patient_reasons


def _toy():
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({f: rng.normal(size=n) for f in NUM_FEATURES})
    X["esi"] = rng.integers(1, 6, n)
    for f in CAT_FEATURES:
        X[f] = rng.choice(["a", "b"], n)
    y = (X["esi"] <= 2).astype(int)          # admission driven by ESI only
    return build_pipeline().fit(X, y), X


def test_shap_values_reconstruct_log_odds():
    model, X = _toy()
    expl = explain(model, X.iloc[:100], X.iloc[100:110])
    logit = model.decision_function(X.iloc[100:110])
    assert np.allclose(expl.values.sum(axis=1) + expl.base_values, logit, atol=1e-6)


def test_esi_is_top_feature():
    model, X = _toy()
    expl = explain(model, X.iloc[:100], X.iloc[100:300])
    assert global_importance(expl).iloc[0]["feature"] == "esi"
    assert len(patient_reasons(expl, 0, top=3)) == 3


def test_grouping_preserves_total_and_merges_one_hot():
    from explainability.shap_explain import group_by_feature
    model, X = _toy()
    expl = explain(model, X.iloc[:100], X.iloc[100:110])
    g = group_by_feature(expl, NUM_FEATURES, CAT_FEATURES)
    assert set(g.feature_names) == set(NUM_FEATURES + CAT_FEATURES)
    assert np.allclose(g.values.sum(axis=1), expl.values.sum(axis=1))
