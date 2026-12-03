from openai import OpenAI

from app.config import (
    OPENAI_API_KEY,
    OPENAI_MODEL
)


client = OpenAI(api_key=OPENAI_API_KEY)


def generate_response(
    question: str,
    instructions: str
) -> str:

    response = client.responses.create(
        model=OPENAI_MODEL,
        instructions=instructions,
        input=question,
        store=False
    )

    return response.output_text