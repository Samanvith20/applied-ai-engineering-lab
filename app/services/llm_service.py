from openai import OpenAI

from app.config import (
    OPENAI_API_KEY,
    OPENAI_MODEL,
    PROMPTS_DIR,
)


client = OpenAI(api_key=OPENAI_API_KEY)

PROMPT_VERSION = "v1_baseline"

PROMPT_PATH = (
    PROMPTS_DIR
    / "customer_support"
    / f"{PROMPT_VERSION}.txt"
)


def generate_response(question: str) -> dict:

    instructions = PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    response = client.responses.create(
        model=OPENAI_MODEL,
        instructions=instructions,
        input=question,
        store=False
    )

    return {
        "question": question,
        "answer": response.output_text,
        "model": OPENAI_MODEL,
        "prompt_version": PROMPT_VERSION
    }