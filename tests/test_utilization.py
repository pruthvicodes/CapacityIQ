"""Tests for the Module 5 utilization analytics."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analytics.utilization import bed_utilization, build_database, run_query


def test_bed_utilization_with_unmet_demand():
    assignments = pd.DataFrame({"bed_type": ["ICU", "ICU", "General"]})
    unassigned = pd.DataFrame({"required_bed_type": ["ICU", "ICU"]})
    out = bed_utilization(assignments, {"ICU": 2, "General": 4}, unassigned).set_index("bed_type")

    assert out.loc["ICU", "utilization_%"] == 100.0
    assert out.loc["ICU", "unmet"] == 2
    assert out.loc["ICU", "demand_vs_capacity_%"] == 200.0
    assert out.loc["General", "utilization_%"] == 25.0


def test_sql_aggregation(tmp_path):
    db = tmp_path / "t.db"
    build_database(db, pd.DataFrame({"Month": [1, 1, 2], "Arrivals": [100, 200, 50]}))
    out = run_query(db, "SELECT Month, AVG(Arrivals) AS a FROM ed_daily GROUP BY Month ORDER BY Month")
    assert out["a"].tolist() == [150.0, 50.0]
