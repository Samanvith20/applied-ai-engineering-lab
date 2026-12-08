
import sys
from pathlib import Path

# When launched as a file, Python searches this directory first. Add the
# repository root so ``modules`` (and its dependency ``app``) can be found.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.m02_evaluation.document_loader import load_documents
from modules.m02_evaluation.chunker import chunk_documents
from modules.m02_evaluation.embedding_service import generate_embeddings


# Step 1: Load documents
documents = load_documents()

# Step 2: Convert documents into chunks
chunks = chunk_documents(documents)

# Step 3: Extract text from chunks
texts = [chunk["content"] for chunk in chunks]

# Step 4: Generate embeddings
embeddings = generate_embeddings(texts)

# Step 5: Inspect the results
print(f"Total chunks: {len(chunks)}")
print(f"Total embeddings: {len(embeddings)}")

for chunk, embedding in zip(chunks, embeddings):
    print("\n------------------------------")
    print(f"Chunk ID: {chunk['chunk_id']}")
    print(f"Source: {chunk['source']}")
    print(f"Vector dimensions: {len(embedding)}")
    print(f"First 5 vector values: {embedding[:5]}")
