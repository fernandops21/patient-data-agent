"""Train both models on the patient table and save them.

Follows SageMaker Script Mode: inside a training job, the data folder comes from SM_CHANNEL_TRAIN and the
output folder from SM_MODEL_DIR; run locally, it reads data/ and writes artifacts/ (git-ignored).
"""
import os
from pathlib import Path

from patient_data_agent.config import ARTIFACTS_DIR, PATIENTS_CSV
from patient_data_agent.data import load_patients
from patient_data_agent.models import save_bundle, train_lab, train_outcome

if __name__ == "__main__":
    data_dir = Path(os.environ.get("SM_CHANNEL_TRAIN", PATIENTS_CSV.parent))
    out_dir = Path(os.environ.get("SM_MODEL_DIR", ARTIFACTS_DIR))
    df = load_patients(data_dir / PATIENTS_CSV.name)
    for name, train in {"outcome": train_outcome, "lab": train_lab}.items():
        bundle = train(df)
        save_bundle(bundle, out_dir / f"{name}.joblib")
        print(name, {k: round(v, 4) for k, v in bundle["metrics"].items()})
