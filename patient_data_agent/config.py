"""Project paths and settings. Secrets and switches come from environment variables (or a local .env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# The synthetic table the assistant answers over. DATASET_CSV=signal.csv swaps in the variant with real signal.
PATIENTS_CSV = ROOT / "data" / os.getenv("DATASET_CSV", "noise.csv")
DOCS_ZIP = ROOT / "data" / "documents.zip"
ARTIFACTS_DIR = ROOT / "artifacts"
CHROMA_DIR = ARTIFACTS_DIR / "chroma"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")  # "anthropic" or "bedrock"
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
SQL_BACKEND = os.getenv("SQL_BACKEND", "duckdb")  # "duckdb" (local) or "athena" (AWS)
AWS_REGION = os.getenv("AWS_REGION", "us-east-2")
DATA_SOURCE = os.getenv("DATA_SOURCE", "local")  # "local" or "s3": download data and artifacts from the bucket first
S3_BUCKET = os.getenv("S3_BUCKET", "")
ATHENA_DATABASE = os.getenv("ATHENA_DATABASE", "patient_data_agent")
