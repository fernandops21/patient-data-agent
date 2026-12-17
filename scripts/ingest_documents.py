"""Read the documents, de-identify and split them, and build the search index in artifacts/chroma (git-ignored)."""
from patient_data_agent.documents import build_index, parse_document, read_unique_documents

if __name__ == "__main__":
    docs = [parse_document(text) for text in read_unique_documents()]
    build_index(docs)
    print(f"Indexed {len(docs)} documents as {sum(len(d['chunks']) for d in docs)} section pieces")
