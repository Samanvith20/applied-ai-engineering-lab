from fastapi import APIRouter

from app.config import (
    OPENAI_MODEL,
    PROMPTS_DIR
)

from app.schemas.chat import (
    ChatRequest,
    ChatResponse
)

from app.services.llm_service import generate_response


router = APIRouter(
    prefix="/hallucination",
    tags=["Module 1 - Hallucination Reduction"]
)


PROMPT_VERSION = "v1_baseline"

PROMPT_PATH = (
    PROMPTS_DIR
    / "customer_support"
    / f"{PROMPT_VERSION}.txt"
)


@router.post(
    "/baseline",
    response_model=ChatResponse
)
def baseline_chat(request: ChatRequest):

    instructions = PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    answer = generate_response(
        question=request.question,
        instructions=instructions
    )

    return ChatResponse(
        question=request.question,
        answer=answer,
        model=OPENAI_MODEL,
        prompt_version=PROMPT_VERSION
    )