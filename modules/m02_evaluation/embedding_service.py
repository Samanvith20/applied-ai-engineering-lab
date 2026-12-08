
from openai import OpenAI
from app.config import OPENAI_API_KEY


client = OpenAI(api_key=OPENAI_API_KEY)

EMBEDDING_MODEL = "text-embedding-3-small"


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )

    # Keep embeddings in the same order as the input texts.
    embeddings = sorted(response.data, key=lambda item: item.index)

    return [item.embedding for item in embeddings]
