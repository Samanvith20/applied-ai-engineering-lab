
import sys
from pathlib import Path

# Direct execution starts Python in this script's directory. Add the
# repository root so the sibling ``modules`` package is importable.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.m02_evaluation.document_loader import load_documents
from modules.m02_evaluation.chunker import chunk_documents


documents = load_documents()
chunks = chunk_documents(documents)

print(f"Total documents: {len(documents)}")
print(f"Total chunks: {len(chunks)}")

for chunk in chunks:
    print("\n------------------------------")
    print(f"Chunk ID: {chunk['chunk_id']}")
    print(f"Source: {chunk['source']}")
    print(f"Content: {chunk['content']}")
