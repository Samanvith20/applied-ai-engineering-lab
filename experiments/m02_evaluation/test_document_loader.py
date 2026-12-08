
import sys
from pathlib import Path

# Direct execution adds this script's directory to Python's import path, not
# the repository root where the ``modules`` package lives.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.m02_evaluation.document_loader import load_documents


documents = load_documents()

print(f"Total documents loaded: {len(documents)}")

for document in documents:
    print("\n------------------------------")
    print(f"Document ID: {document['document_id']}")
    print(f"Source: {document['source']}")
    print(f"Content: {document['content']}")
