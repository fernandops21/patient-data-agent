import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_documents import main as generate_documents  # noqa: E402

import patient_data_agent.tools as tools  # noqa: E402
from patient_data_agent.data import load_patients  # noqa: E402
from patient_data_agent.documents import build_index, load_index, parse_document, read_unique_documents  # noqa: E402
from patient_data_agent.models import save_bundle, train_lab, train_outcome  # noqa: E402
from patient_data_agent.tools import (ALL_TOOLS, ensure_read_only, predict_lab_tool, predict_outcome_tool,  # noqa: E402
                                   query_patients, read_document, run_sql, search_documents)


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    """Trained bundles + document index in a temp dir, so tests need no prior setup steps."""
    root = tmp_path_factory.mktemp("artifacts")
    df = load_patients()
    save_bundle(train_outcome(df), root / "outcome.joblib")
    save_bundle(train_lab(df), root / "lab.joblib")
    zip_path = root / "documents.zip"
    generate_documents(zip_path)
    docs = [parse_document(t) for t in read_unique_documents(zip_path)]
    try:
        build_index(docs, root / "chroma")
    except Exception as e:  # first run downloads the embedding model; offline CI cannot
        pytest.skip(f"embedding model unavailable: {e}")
    tools.ARTIFACTS_DIR = root
    tools._bundle.cache_clear()
    tools._index.cache_clear()
    original_index = tools._index
    tools._index = lambda: load_index(root / "chroma")
    yield root
    tools._index = original_index
    tools._bundle.cache_clear()


@pytest.mark.parametrize("sql", ["DROP TABLE patients", "SELECT 1; DELETE FROM patients",
                                 "INSERT INTO patients VALUES (1)", "COPY patients TO 'x.csv'",
                                 "UPDATE patients SET bmi = 0", "SELECT 1; SELECT 2"])
def test_guard_rejects_anything_but_one_select(sql):
    with pytest.raises(ValueError):
        ensure_read_only(sql)


def test_guard_accepts_one_select():
    assert ensure_read_only("SELECT 1;") == "SELECT 1"


def test_run_sql_counts_smokers():
    df = run_sql("SELECT COUNT(*) AS n FROM patients WHERE smoker = 'Yes'")
    assert df.n[0] == (load_patients().smoker == "Yes").sum()


def test_query_tool_returns_error_text_instead_of_raising():
    out = query_patients.invoke({"sql": "DROP TABLE patients"})
    assert "error" in out.lower()


def test_outcome_tool_reports_baseline_and_unknowns(artifacts):
    out = json.loads(predict_outcome_tool.invoke({"age": 55, "sex": "Male", "bmi": 27.5}))
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-6
    assert "smoker" in out["unknown_features"]
    assert "baseline" in out["model_note"].lower()


def test_lab_tool_without_bmi_is_wide(artifacts):
    out = json.loads(predict_lab_tool.invoke({"age": 44, "sex": "Female"}))
    low, high = out["interval_95"]
    assert high - low > 10 and "bmi" in out["unknown_features"]


def test_search_filters_by_age(artifacts):
    out = json.loads(search_documents.invoke({"query": "diabetes treatment plan", "min_age": 50}))
    assert out["results"] and all(r["age"] >= 50 for r in out["results"])


def test_search_with_no_match_says_so_instead_of_returning_closest(artifacts):
    out = json.loads(search_documents.invoke({"query": "diabetes treatment plan", "min_age": 60}))
    assert out["results"] == [] and "no document" in out["note"].lower()


def test_read_document_returns_its_sections(artifacts):
    hit = json.loads(search_documents.invoke({"query": "myocardial infarction", "section": "Diagnosis"}))["results"][0]
    doc = json.loads(read_document.invoke({"doc_id": hit["doc_id"]}))
    assert "Medications" in {s["section"] for s in doc["sections"]}


def test_all_tools_registered():
    assert {t.name for t in ALL_TOOLS} == {"query_patients", "predict_outcome_tool", "predict_lab_tool",
                                            "search_documents", "read_document"}


def test_sql_cannot_read_files_from_disk():
    with pytest.raises(Exception):
        run_sql("SELECT * FROM read_csv('data/noise.csv')")
