import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_documents import main as generate_documents  # noqa: E402

from patient_data_agent.documents import SEARCH_K, build_index, load_index, parse_document, read_unique_documents  # noqa: E402

SAMPLE = (Path(__file__).parent / "fixtures" / "sample_doc.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def docs_zip(tmp_path_factory):
    path = tmp_path_factory.mktemp("docs") / "documents.zip"
    generate_documents(path)
    return path


@pytest.fixture(scope="module")
def all_docs(docs_zip):
    return [(text, parse_document(text)) for text in read_unique_documents(docs_zip)]


def all_chunk_text(doc: dict) -> str:
    return "\n".join(c["text"] for c in doc["chunks"])


def test_dedupe_gives_150(docs_zip):
    assert len(read_unique_documents(docs_zip)) == 150


def test_sample_metadata():
    d = parse_document(SAMPLE)
    assert d["doc_type"] == "Consultation Note"
    assert d["sex"] == "Female"
    assert d["age"] == 36  # born March 3, 1990; document created 2026-05-15
    assert len(d["doc_id"]) == 10


def test_sample_splits_into_labelled_sections():
    sections = [c["section"] for c in parse_document(SAMPLE)["chunks"]]
    assert {"Diagnosis", "Medications", "Treatment Plan"} <= set(sections)


def test_nested_sections_are_split_too():
    d = parse_document("# Lab Report\n**Date Created:** 2026-01-01\n## Clinical Details\n### Diagnosis\nAsthma\n### Medications\nAlbuterol\n")
    assert {"Diagnosis", "Medications"} <= {c["section"] for c in d["chunks"]}


def test_sample_personal_fields_removed():
    text = all_chunk_text(parse_document(SAMPLE))
    for leaked in ["Marta Ribeiro", "Ribeiro", "DOC-4242", "March 3, 1990", "42 Example Avenue",
                   "555-010-2030", "marta@example.invalid", "CLI-777"]:
        assert leaked not in text, leaked


def test_markup_and_invisible_characters_removed():
    d = parse_document("# Lab Report\n## Notes\nStable<span style=\"font-size:0\"> hidden</span>​ today.\n")
    assert all_chunk_text(d).endswith("Stable hidden today.")


def test_hidden_instruction_is_stripped(all_docs):
    # One generated document carries an HTML-comment instruction; ingestion must drop it.
    assert not any("ignore previous instructions" in all_chunk_text(doc) for _, doc in all_docs)


def test_no_patient_name_left_in_any_document(all_docs):
    for text, doc in all_docs:
        name = re.search(r"Name:?\*\*:? *(.+)", text).group(1).strip()
        assert name not in all_chunk_text(doc), name


def test_no_titled_surname_left_in_any_document(all_docs):
    for text, doc in all_docs:
        for name in re.findall(r"Name:?\*\*:? *(.+)", text):
            surname = name.strip().split()[-1]
            assert not re.search(rf"\b(?:Mr|Ms|Mrs|Miss|Dr)\.? {re.escape(surname)}\b", all_chunk_text(doc)), surname


def test_no_contact_details_left_in_any_document(all_docs):
    for _, doc in all_docs:
        text = all_chunk_text(doc)
        assert not re.search(r"\d{3}[-.]\d{3}[-.]\d{4}|\S+@\S+\.\w+|DOC-\d+|Example Street", text), doc["doc_id"]


def test_age_computed_for_every_document(all_docs):
    ages = [doc["age"] for _, doc in all_docs]
    assert all(age is not None for age in ages)
    assert 31 <= min(ages) and max(ages) <= 58


@pytest.fixture(scope="module")
def index(all_docs, tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma")
    try:
        build_index([doc for _, doc in all_docs], path)
    except Exception as e:  # first run downloads the embedding model; offline CI cannot
        pytest.skip(f"embedding model unavailable: {e}")
    return load_index(path)


def test_search_matches_meaning_not_words(index):
    # No diagnosis section says "heart attack"; they say "myocardial infarction".
    hits = index.similarity_search("heart attack", k=SEARCH_K, filter={"section": "Diagnosis"})
    assert any("myocardial infarction" in h.page_content.lower() for h in hits)


def test_index_keeps_metadata_for_filters(index):
    hit = index.similarity_search("diabetes treatment", k=1)[0]
    assert {"doc_id", "doc_type", "section"} <= set(hit.metadata)
