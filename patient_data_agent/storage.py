"""S3 as the project store: raw data, trained models, the document index and the patient table for Athena.

Layout in the bucket:  raw/  (patient CSV, documents zip)   artifacts/  (models, chroma index)
                       patients/  (Parquet, read by Athena)  athena-results/  (query outputs)
                       logs/  (questions, answers and feedback from the deployed app)
"""
import json
from pathlib import Path

from patient_data_agent.config import ARTIFACTS_DIR, ATHENA_DATABASE, AWS_REGION, PATIENTS_CSV, S3_BUCKET

FOLDERS = {"raw": PATIENTS_CSV.parent, "artifacts": ARTIFACTS_DIR}  # raw/ holds data/ (CSVs + documents.zip)


def aws_session():
    import boto3
    return boto3.Session(region_name=AWS_REGION)


def _s3():
    return aws_session().client("s3")


def upload() -> int:
    """Copy data/raw and artifacts/ to the bucket. Returns the number of files uploaded."""
    s3, n = _s3(), 0
    for prefix, folder in FOLDERS.items():
        for path in Path(folder).rglob("*"):
            if path.is_file():
                s3.upload_file(str(path), S3_BUCKET, f"{prefix}/{path.relative_to(folder).as_posix()}")
                n += 1
    return n


def download() -> int:
    """Copy raw/ and artifacts/ from the bucket into the local folders (used when DATA_SOURCE=s3)."""
    s3, n = _s3(), 0
    for prefix, folder in FOLDERS.items():
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=S3_BUCKET, Prefix=f"{prefix}/"):
            for obj in page.get("Contents", []):
                target = Path(folder) / obj["Key"][len(prefix) + 1:]
                target.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(S3_BUCKET, obj["Key"], str(target))
                n += 1
    return n


def save_log(record: dict) -> None:
    """One small S3 object per logged event (S3 objects can't be appended to): logs/<date>/<time>-<session>-<type>.json."""
    key = f"logs/{record['time'][:10]}/{record['time']}-{record['session']}-{record['type']}-{record.get('turn', 0)}.json"
    _s3().put_object(Bucket=S3_BUCKET, Key=key, Body=json.dumps(record).encode(), ContentType="application/json")


def read_logs() -> list[dict]:
    """Every logged event in the bucket, oldest first."""
    s3, records = _s3(), []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=S3_BUCKET, Prefix="logs/"):
        for obj in page.get("Contents", []):
            records.append(json.loads(s3.get_object(Bucket=S3_BUCKET, Key=obj["Key"])["Body"].read()))
    return sorted(records, key=lambda r: r["time"])


def publish_patients_table() -> None:
    """Write the patient table as Parquet in the bucket and register it in the Glue catalog, so Athena can query it."""
    import awswrangler as wr
    from patient_data_agent.data import load_patients

    session = aws_session()
    wr.catalog.create_database(ATHENA_DATABASE, exist_ok=True, boto3_session=session)
    wr.s3.to_parquet(load_patients(), path=f"s3://{S3_BUCKET}/patients/", dataset=True, mode="overwrite",
                     database=ATHENA_DATABASE, table="patients", boto3_session=session)
