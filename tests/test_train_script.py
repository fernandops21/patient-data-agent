import os
import subprocess
import sys

from patient_data_agent.config import PATIENTS_CSV, ROOT


def test_train_script_uses_sagemaker_folders(tmp_path):
    env = {**os.environ, "SM_CHANNEL_TRAIN": str(PATIENTS_CSV.parent), "SM_MODEL_DIR": str(tmp_path)}
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py")], env=env, check=True, capture_output=True)
    assert (tmp_path / "outcome.joblib").exists() and (tmp_path / "lab.joblib").exists()
