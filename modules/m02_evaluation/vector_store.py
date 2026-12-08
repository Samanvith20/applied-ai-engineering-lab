
import chromadb
from pathlib import Path

from app.config import BASE_DIR
from modules.m02_evaluation.embedding_service import generate_embeddings


CHROMA_PATH = BASE_DIR / "data" / "chroma"
COLLECTION_NAME = "customer_support_policies"

client = chromadb.PersistentClient(path=str(CHROMA_PATH))

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def index_documents(chunks):
    if not chunks:
        raise ValueError("No document chunks provided.")

    texts = [chunk["content"] for chunk in chunks]

    embeddings = generate_embeddings(texts)

    collection.upsert(
        ids=[chunk["chunk_id"] for chunk in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {
                "document_id": chunk["document_id"],
                "source": chunk["source"]
            }
            for chunk in chunks
        ]
    )

    return collection.count()


def retrieve_documents(question: str, top_k: int = 3):
    query_embedding = generate_embeddings([question])[0]

    total_documents = collection.count()

    if total_documents == 0:
        raise RuntimeError("Vector store is empty. Index documents first.")

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_documents),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_documents = []

    for index, chunk_id in enumerate(results["ids"][0]):
        retrieved_documents.append({
            "chunk_id": chunk_id,
            "content": results["documents"][0][index],
            "metadata": results["metadatas"][0][index],
            "distance": results["distances"][0][index]
        })

    return retrieved_documents
