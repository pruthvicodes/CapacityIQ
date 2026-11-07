"""Tests for the Module 3 bed-allocation engine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from allocation.allocator import Patient, allocate, build_bed_inventory


def test_capacity_and_uniqueness():
    beds = build_bed_inventory({"ICU": 1, "General": 1})
    patients = [
        Patient("P1", 1, "ICU", {"ventilator", "monitor"}),
        Patient("P2", 2, "ICU", {"ventilator", "monitor"}),   # no ICU bed left
        Patient("P3", 3, "General", {"monitor"}),
    ]
    assignments, unassigned = allocate(patients, beds)

    assert len(assignments) == 2
    assert len(unassigned) == 1
    assert assignments["bed_id"].nunique() == len(assignments)       # C2: no bed reused
    assert assignments["patient_id"].nunique() == len(assignments)   # C1: no patient twice
    assert unassigned.iloc[0]["patient_id"] == "P2"
    assert "capacity" in unassigned.iloc[0]["reason"]


def test_priority_order():
    # When two patients compete for one ICU bed, the more urgent (lower ESI) wins.
    beds = build_bed_inventory({"ICU": 1})
    patients = [
        Patient("Low", 2, "ICU", {"ventilator", "monitor"}),
        Patient("High", 1, "ICU", {"ventilator", "monitor"}),
    ]
    assignments, unassigned = allocate(patients, beds)

    assert assignments.iloc[0]["patient_id"] == "High"
    assert unassigned.iloc[0]["patient_id"] == "Low"


def test_type_compatibility():
    # A General patient must not be placed in an ICU bed.
    beds = build_bed_inventory({"ICU": 2})
    patients = [Patient("P1", 3, "General", {"monitor"})]
    assignments, unassigned = allocate(patients, beds)

    assert len(assignments) == 0
    assert len(unassigned) == 1
    assert "no General bed exists" in unassigned.iloc[0]["reason"]
