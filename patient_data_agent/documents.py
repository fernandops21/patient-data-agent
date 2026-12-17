"""Case documents -> de-identified, section-labelled pieces in a vector index (decisions in 02_documents_eda)."""
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from patient_data_agent.config import CHROMA_DIR, DOCS_ZIP

PERSONAL_FIELDS = "Patient ID|Name|Date of Birth|Address|Contact Number|Contact Email|Clinician ID|Phone|Email"
DATE = r"(\d{4}-\d{2}-\d{2}|[A-Z][a-z]+ \d{1,2}, \d{4})"
HIDDEN = re.compile(r"<[^>]+>|[​‌‍⁠﻿]")  # markup and invisible characters
# How many pieces a search returns. Measured: for "heart attack", the "myocardial infarction" diagnoses rank
# 4th-5th behind chest pain and angina, so the search goes deeper and the language model reads every piece.
SEARCH_K = 8


def _fingerprint(text: str) -> str:
    return hashlib.md5(" ".join(text.split()).encode()).hexdigest()


def read_unique_documents(zip_path: Path = DOCS_ZIP) -> list[str]:
    """One copy of each document: the zip holds every document 7 times under different names."""
    with zipfile.ZipFile(zip_path) as zf:
        texts = [zf.read(n).decode() for n in sorted(zf.namelist()) if n.endswith(".md")]
    seen = set()
    return [t for t in texts if not (_fingerprint(t) in seen or seen.add(_fingerprint(t)))]


def _field(text: str, label: str) -> str | None:
    match = re.search(rf"\*\*{label}:?\*\*:? *(.+)", text)
    return match.group(1).strip() if match else None


def _age(text: str) -> int | None:
    """Age when the document was written: creation date minus date of birth."""
    dates = [re.search(rf"\*\*{label}:?\*\*:? *{DATE}", text) for label in ("Date of Birth", "Date Created")]
    if not all(dates):
        return None
    born, written = (pd.to_datetime(m.group(1), format="mixed") for m in dates)
    return int((written - born).days // 365.25)


def parse_document(text: str) -> dict:
    text = HIDDEN.sub("", text)
    doc_type = re.split(r":| - | \(", text.split("\n", 1)[0].lstrip("# "))[0].strip()
    clean = re.sub(rf"(?m)^.*\*\*(?:{PERSONAL_FIELDS})[^*]*\*\*.*\n?", "", text)
    for name in re.findall(r"\*\*Name:?\*\*:? *(.+)", text):  # names also appear in the narrative ("Ms. Doe, a 39-year-old")
        surname = re.escape(name.strip().split()[-1])
        clean = re.sub(rf"{re.escape(name.strip())}|\b(?:Mr|Ms|Mrs|Miss|Dr)\.? {surname}\b", "[name removed]", clean)
    parts = re.split(r"(?m)^#{2,3} +(.+?) *$", clean)  # [preamble, header, body, header, body, ...]
    chunks = []
    for header, body in zip(parts[1::2], parts[2::2]):
        body = re.sub(r"(?m)^-{3,}\s*$", "", body).strip()
        if body and header.strip() != "Patient Information":
            chunks.append({"section": header.strip(), "text": f"{doc_type} | {header.strip()}\n{body}"})
    return {"doc_id": _fingerprint(text)[:10], "doc_type": doc_type, "age": _age(text),
            "sex": _field(text, "Gender"), "chunks": chunks}


def _embeddings():
    # Small local embedding model: free, no API key, runs on CPU. Used directly through
    # fastembed (the langchain-community wrapper is sunset); bge-small-en-v1.5 needs no
    # query/document prefix.
    from fastembed import TextEmbedding
    from langchain_core.embeddings import Embeddings

    class FastEmbed(Embeddings):
        def __init__(self):
            self.model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

        def embed_documents(self, texts):
            return [v.tolist() for v in self.model.embed(texts)]

        def embed_query(self, text):
            return next(iter(self.model.embed([text]))).tolist()

    return FastEmbed()


def build_index(docs: list[dict], persist_dir: Path = CHROMA_DIR):
    """One index entry per section, labelled with its document's type, age and sex for filtering."""
    from langchain_chroma import Chroma
    from langchain_core.documents import Document

    shutil.rmtree(persist_dir, ignore_errors=True)
    pieces = [Document(chunk["text"], metadata={k: v for k, v in {"doc_id": d["doc_id"], "doc_type": d["doc_type"], "section": chunk["section"],
                                                                     "age": d["age"], "sex": d["sex"]}.items() if v is not None})
              for d in docs for chunk in d["chunks"]]
    return Chroma.from_documents(pieces, _embeddings(), persist_directory=str(persist_dir), collection_name="documents")


def load_index(persist_dir: Path = CHROMA_DIR):
    from langchain_chroma import Chroma
    return Chroma(collection_name="documents", embedding_function=_embeddings(), persist_directory=str(persist_dir))
