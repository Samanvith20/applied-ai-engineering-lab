
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

KNOWLEDGE_BASE_DIR = (
    BASE_DIR
    / "datasets"
    / "m02_evaluation"
    / "knowledge_base"
)


def load_documents():
    documents = []

    for file_path in KNOWLEDGE_BASE_DIR.glob("*.txt"):
        content = file_path.read_text(encoding="utf-8").strip()

        documents.append({
            "document_id": file_path.stem,
            "content": content,
            "source": file_path.name
        })

    return documents
