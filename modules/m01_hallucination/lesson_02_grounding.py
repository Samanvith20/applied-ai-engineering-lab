import json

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


PROMPT_VERSION = "v2_grounded"


PROJECT_ROOT = PROMPTS_DIR.parent

PROMPT_PATH = (
    PROMPTS_DIR
    / "customer_support"
    / f"{PROMPT_VERSION}.txt"
)

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "business_policy.json"
)


@router.post(
    "/grounded",
    response_model=ChatResponse
)
def grounded_chat(request: ChatRequest):

    # 1. Load grounding instructions
    instructions = PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    # 2. Load authoritative business information
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        business_information = json.load(file)

    # 3. Convert JSON data into text
    context = json.dumps(
        business_information,
        indent=2,
        ensure_ascii=False
    )

    # 4. Execute the LLM with business context
    answer = generate_response(
        question=request.question,
        instructions=instructions,
        context=context
    )

    # 5. Return response
    return ChatResponse(
        question=request.question,
        answer=answer,
        model=OPENAI_MODEL,
        prompt_version=PROMPT_VERSION
    )