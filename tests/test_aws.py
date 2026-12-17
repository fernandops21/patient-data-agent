"""AWS checks. The Athena ones are opt-in against a real account:
RUN_AWS_TESTS=1 pytest tests/test_aws.py (costs fractions of a cent). The log-layout
check runs locally with a fake S3 client; no test calls the language model."""
import os

import pytest

import patient_data_agent.storage as storage
from patient_data_agent.data import load_patients
from patient_data_agent.tools import run_sql

aws = pytest.mark.skipif(os.getenv("RUN_AWS_TESTS") != "1", reason="set RUN_AWS_TESTS=1 to run against AWS")


@aws
def test_athena_counts_smokers_like_duckdb():
    df = run_sql("SELECT COUNT(*) AS n FROM patients WHERE smoker = 'Yes'", backend="athena")
    assert df.n[0] == (load_patients().smoker == "Yes").sum()


@aws
def test_athena_rejects_writes_before_reaching_aws():
    with pytest.raises(ValueError):
        run_sql("DROP TABLE patients", backend="athena")


class FakeS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[Key] = Body


def test_save_log_key_layout(monkeypatch):
    fake = FakeS3()
    monkeypatch.setattr(storage, "_s3", lambda: fake)
    storage.save_log({"time": "2026-12-16T10:00:00+00:00", "session": "abc123",
                      "type": "answer", "turn": 1})
    assert list(fake.objects) == ["logs/2026-12-16/2026-12-16T10:00:00+00:00-abc123-answer-1.json"]
