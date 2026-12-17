"""Publish the project to S3: raw data, trained models and document index, plus the patient table for Athena.

Usage: python scripts/sync_s3.py          (needs S3_BUCKET and AWS credentials in .env; run after train.py and
                                            ingest_documents.py)
"""
from patient_data_agent.config import ATHENA_DATABASE, S3_BUCKET
from patient_data_agent.storage import publish_patients_table, upload

if __name__ == "__main__":
    if not S3_BUCKET:
        raise SystemExit("S3_BUCKET is not set (see .env.example)")
    print(f"Uploaded {upload()} files to s3://{S3_BUCKET}/")
    publish_patients_table()
    print(f"Patient table published as Parquet and registered as {ATHENA_DATABASE}.patients for Athena")
