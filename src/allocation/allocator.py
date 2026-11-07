"""Module 3: Bed & Resource Allocation (rule-based greedy best-fit).

Assigns admitted ED patients to beds under compatibility and capacity constraints.
This is NOT an optimizer (no MILP / genetic algorithm): it is a transparent greedy
heuristic that serves the most urgent patients first and gives each the first
compatible, free bed. Complexity: O(n log n + n*m) for n patients and m beds.

Constraints enforced (see report Section 3.1.4):
  C1 each patient gets at most one bed      C2 each bed holds at most one patient
  C3 assignment matches bed type + equipment  C4 allocations cannot exceed capacity
"""
from dataclasses import dataclass
from typing import List, Tuple
import pandas as pd

# Standard equipment provided by each bed type.
BED_EQUIPMENT = {
    "General": {"monitor"},
    "ICU": {"ventilator", "monitor"},
    "Isolation": {"monitor", "negative_pressure"},
}


@dataclass
class Bed:
    bed_id: str
    bed_type: str
    equipment: set
    occupied: bool = False


@dataclass
class Patient:
    patient_id: str
    esi: int                    # 1 = most urgent ... 5 = least urgent
    required_bed_type: str
    required_equipment: set


def build_bed_inventory(counts: dict) -> List[Bed]:
    """Create the (self-defined) bed inventory, e.g. {'General': 15, 'ICU': 6}."""
    beds = []
    for bed_type, n in counts.items():
        for i in range(1, n + 1):
            beds.append(Bed(f"{bed_type[:3].upper()}-{i:02d}", bed_type,
                            set(BED_EQUIPMENT[bed_type])))
    return beds


def patients_from_admissions(df: pd.DataFrame, n: int = 30,
                             random_state: int = 42) -> List[Patient]:
    """Build a batch of patients needing beds from Module 2's admitted patients.

    Priority comes from the triage ESI level; required bed type from a simple rule
    (ESI 1-2 -> ICU, otherwise General). These mappings are stated assumptions.
    """
    admitted = df[df["admitted"] == 1].copy()
    admitted["esi"] = admitted["esi"].fillna(3).astype(int)
    sample = (admitted.sample(min(n, len(admitted)), random_state=random_state)
                      .reset_index(drop=True))
    patients = []
    for i, row in sample.iterrows():
        esi = int(row["esi"])
        bed_type = "ICU" if esi <= 2 else "General"
        patients.append(Patient(f"P{i + 1:03d}", esi, bed_type,
                                set(BED_EQUIPMENT[bed_type])))
    return patients


def _first_compatible(patient: Patient, beds: List[Bed]):
    for bed in beds:
        if (not bed.occupied
                and bed.bed_type == patient.required_bed_type
                and patient.required_equipment <= bed.equipment):
            return bed
    return None


def _reason(patient: Patient, beds: List[Bed]) -> str:
    same_type = [b for b in beds if b.bed_type == patient.required_bed_type]
    if not same_type:
        return f"no {patient.required_bed_type} bed exists"
    if all(b.occupied for b in same_type):
        return f"all {patient.required_bed_type} beds occupied (capacity reached)"
    return f"no {patient.required_bed_type} bed with required equipment"


def allocate(patients: List[Patient],
             beds: List[Bed]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Greedy best-fit allocation. Returns (assignments, unassigned) as DataFrames."""
    order = sorted(patients, key=lambda p: p.esi)        # most urgent first
    assignments, unassigned = [], []
    for p in order:
        bed = _first_compatible(p, beds)
        if bed is not None:
            bed.occupied = True                          # C2: bed now taken
            assignments.append({"patient_id": p.patient_id, "esi": p.esi,
                                "bed_type": p.required_bed_type, "bed_id": bed.bed_id})
        else:
            unassigned.append({"patient_id": p.patient_id, "esi": p.esi,
                               "required_bed_type": p.required_bed_type,
                               "reason": _reason(p, beds)})
    return pd.DataFrame(assignments), pd.DataFrame(unassigned)
