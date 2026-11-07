"""Tests for the Module 4 staff shift demand estimator."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from staffing.estimator import estimate_staffing


def test_required_nurses_math():
    # 80 patients, all in one shift, ratio 1:4 -> 20 nurses required.
    out = estimate_staffing(80, {"S": 25}, ratio=4, shift_fractions={"S": 1.0})
    row = out.iloc[0]
    assert row["patients"] == 80
    assert row["required_nurses"] == 20
    assert row["gap"] == 5
    assert row["status"] == "ok"


def test_shortage_detected():
    out = estimate_staffing(80, {"S": 10}, ratio=4, shift_fractions={"S": 1.0})
    assert out.iloc[0]["required_nurses"] == 20
    assert out.iloc[0]["gap"] == -10
    assert out.iloc[0]["status"] == "shortage"


def test_surge_increases_requirement():
    avail = {"S": 100}
    base = estimate_staffing(100, avail, shift_fractions={"S": 1.0})
    surge = estimate_staffing(120, avail, shift_fractions={"S": 1.0})
    assert surge.iloc[0]["required_nurses"] > base.iloc[0]["required_nurses"]
