from openai import OpenAI

from app.config import (
    OPENAI_API_KEY,
    OPENAI_MODEL
)
from pydantic import BaseModel




client = OpenAI(api_key=OPENAI_API_KEY)


def generate_response(
    question: str,
    instructions: str,
    context: str | None = None
) -> str:

    if context:
        user_input = f"""
Business Information:

<context>
{context}
</context>

Customer Question:

{question}
"""
    else:
        user_input = question

    response = client.responses.create(
        model=OPENAI_MODEL,
        instructions=instructions,
        input=user_input,
        store=False
    )

    return response.output_text




def generate_structured_response(
    question: str,
    instructions: str,
    context: str,
    output_schema: type[BaseModel]
) -> BaseModel:

    user_input = f"""
Business Information:

<context>
{context}
</context>

Customer Question:

{question}
"""

    response = client.responses.parse(
        model=OPENAI_MODEL,
        input=[
            {
                "role": "system",
                "content": instructions
            },
            {
                "role": "user",
                "content": user_input
            }
        ],
        text_format=output_schema,
        store=False
    )

    if response.status != "completed":
        raise RuntimeError(
            f"Structured response was not completed: {response.status}"
        )

    if response.output_parsed is None:
        raise RuntimeError(
            "No parsed structured output was returned."
        )

    return response.output_parsed