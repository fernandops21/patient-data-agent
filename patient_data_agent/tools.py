"""The assistant's tools: SQL over the patient table, the two models, and search over the case documents.

Every tool returns text (JSON or CSV) and reports errors as text, so the agent can read them and correct itself.
"""
import json
from functools import cache
from typing import Literal, Optional

import duckdb
import pandas as pd
from langchain_core.tools import tool
from pydantic import Field, create_model

from patient_data_agent.config import ARTIFACTS_DIR, ATHENA_DATABASE, S3_BUCKET, SQL_BACKEND
from patient_data_agent.data import CATEGORICAL, NUMERIC, load_patients
from patient_data_agent.documents import SEARCH_K, load_index
from patient_data_agent.models import load_bundle, predict_lab, predict_outcome
from patient_data_agent.storage import aws_session


@cache
def _patients() -> pd.DataFrame:
    return load_patients()


@cache
def _bundle(name: str) -> dict:
    path = ARTIFACTS_DIR / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python scripts/train.py` first")
    return load_bundle(path)


@cache
def _index():
    return load_index()


# ---------- SQL over the patient table ----------

def ensure_read_only(sql: str) -> str:
    """Accept exactly one SELECT statement, using DuckDB's own parser (not string matching)."""
    statements = duckdb.extract_statements(sql)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError("Only a single SELECT statement is allowed")
    return sql.strip().rstrip(";")


def run_sql(sql: str, limit: int = 200, backend: str = SQL_BACKEND) -> pd.DataFrame:
    sql = ensure_read_only(sql)
    if backend == "athena":  # the same table as Parquet in S3, catalogued in Glue (scripts/sync_s3.py)
        import awswrangler as wr
        return wr.athena.read_sql_query(f"SELECT * FROM ({sql}) LIMIT {limit}", database=ATHENA_DATABASE,
                                        s3_output=f"s3://{S3_BUCKET}/athena-results/", ctas_approach=False,
                                        boto3_session=aws_session())
    con = duckdb.connect(config={"enable_external_access": False})  # a SELECT could otherwise read files from disk
    con.register("patients", _patients())
    return con.execute(f"SELECT * FROM ({sql}) LIMIT {limit}").df()


@tool
def query_patients(sql: str) -> str:
    """Run one read-only SQL SELECT (in the dialect named in the system prompt) on the table `patients` (one row per patient) and return
    the result as CSV. Use it for counts, filters, averages and comparisons across patients."""
    try:
        return run_sql(sql).to_csv(index=False)
    except Exception as e:  # returned to the agent so it can fix the query
        return f"SQL error: {e}"


# ---------- Predictions ----------

FIELD_HINTS = {"urban": "1 = lives in a city, 0 = rural", "readmitted": "1 = readmitted, 0 = not",
               "exercise_frequency": "None, Low, Moderate or High"}


def _patient_schema(name: str):
    fields = {c: (Optional[float], Field(None, description=c)) for c in NUMERIC}
    fields |= {c: (Optional[Literal[tuple(levels)]], Field(None, description=FIELD_HINTS.get(c, c)))
               for c, levels in CATEGORICAL.items()}
    return create_model(name, **fields)


def _given(features: dict) -> dict:
    return {k: v for k, v in features.items() if v is not None}


@tool(args_schema=_patient_schema("OutcomeInput"))
def predict_outcome_tool(**features) -> str:
    """Predict the outcome class (A, B, C or D) for a patient described by any subset of features. Pass only what the
    question states; unknown features are averaged over the patients in the data and listed in the output."""
    bundle = _bundle("outcome")
    result = predict_outcome(_given(features), bundle)
    m = bundle["metrics"]
    result["model_note"] = (f"Cross-validated log loss {m['cv_log_loss']:.3f} vs {m['baseline_log_loss']:.3f} for the "
                            "baseline that answers with the class shares: the model does no better than that baseline.")
    return json.dumps(result)


@tool(args_schema=_patient_schema("LabInput"))
def predict_lab_tool(**features) -> str:
    """Predict lab_value for a patient described by any subset of features. Pass only what the
    question states; unknown features are averaged over the patients in the data and listed in the output."""
    bundle = _bundle("lab")
    result = predict_lab(_given(features), bundle)
    result["model_note"] = (f"lab_value is predicted from BMI alone (cross-validated mean absolute error "
                            f"{bundle['metrics']['cv_mae']:.2f}); without BMI the interval is wide.")
    return json.dumps(result)


# ---------- Case documents ----------

def _filter(min_age, max_age, sex, doc_type, section) -> dict | None:
    conditions = [{"age": {"$gte": min_age}} if min_age is not None else None,
                  {"age": {"$lte": max_age}} if max_age is not None else None,
                  {"sex": sex} if sex else None, {"doc_type": doc_type} if doc_type else None,
                  {"section": section} if section else None]
    conditions = [c for c in conditions if c]
    return None if not conditions else conditions[0] if len(conditions) == 1 else {"$and": conditions}


@tool
def search_documents(query: str, min_age: Optional[int] = None, max_age: Optional[int] = None,
                     sex: Optional[Literal["Female", "Male"]] = None, doc_type: Optional[str] = None,
                     section: Optional[str] = None, k: int = SEARCH_K) -> str:
    """Search the de-identified case documents by meaning. Write the query with clinical terms and synonyms
    (e.g. "myocardial infarction" for heart attack). Optional filters: patient age range, sex, document type
    (e.g. "Lab Report", "Discharge Summary") and section (e.g. "Diagnosis", "Medications", "Treatment Plan").
    Each result is one section of one document; use read_document for the rest of that document."""
    hits = _index().similarity_search(query, k=k, filter=_filter(min_age, max_age, sex, doc_type, section))
    results = [{**h.metadata, "text": h.page_content} for h in hits]
    note = "No document matches these filters." if not results else f"{len(results)} sections from {len({r['doc_id'] for r in results})} documents."
    return json.dumps({"results": results, "note": note})


@tool
def read_document(doc_id: str) -> str:
    """Return every section of one de-identified document, given the doc_id from a search result."""
    found = _index().get(where={"doc_id": doc_id})
    sections = [{"section": m["section"], "text": t} for m, t in zip(found["metadatas"], found["documents"])]
    meta = {k: v for k, v in (found["metadatas"][0] if sections else {}).items() if k != "section"}
    return json.dumps({**meta, "sections": sections} if sections else {"error": f"No document with id {doc_id}"})


ALL_TOOLS = [query_patients, predict_outcome_tool, predict_lab_tool, search_documents, read_document]
