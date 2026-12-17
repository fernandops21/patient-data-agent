"""Loading the patient table and the column definitions shared by notebooks, models and tools."""
from pathlib import Path

import pandas as pd

from patient_data_agent.config import PATIENTS_CSV

TARGET_CLASS = "outcome_class"
TARGET_LAB = "lab_value"

NUMERIC = ["age", "bmi", "medication_count", "days_hospitalized", "glucose", "protein_ratio"]

# Allowed levels per categorical column, in a logical order where one exists.
CATEGORICAL = {
    "sex": ["Female", "Male"],
    "smoker": ["No", "Yes"],
    "clinic_code": ["C1", "C2", "C3", "C4", "C5"],
    "exercise_frequency": ["None", "Low", "Moderate", "High"],
    "diet_quality": ["Poor", "Average", "Good"],
    "income_bracket": ["Low", "Middle", "High"],
    "education_level": ["None", "Primary", "Secondary", "Tertiary"],
    "urban": [0, 1],
    "readmitted": [0, 1],
}

FEATURES = NUMERIC + list(CATEGORICAL)


def load_patients(path: Path = PATIENTS_CSV) -> pd.DataFrame:
    # "None" is a real category (no exercise / no formal education), not a missing value — see notebooks/01_patient_diagnostics.ipynb.
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    if "patient_id" not in df:  # the synthetic table ships without IDs; the SQL schema names one
        df.insert(0, "patient_id", [f"P{i:05d}" for i in range(len(df))])
    return df
