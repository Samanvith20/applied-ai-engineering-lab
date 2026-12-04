import json
from pathlib import Path

from fastapi import APIRouter

from app.config import OPENAI_MODEL, PROMPTS_DIR
from app.schemas.chat import (
    ChatRequest,
    StructuredChatResponse,
    NovaStoreStructuredAnswer
)
from app.services.llm_service import generate_structured_response


router = APIRouter(
    prefix="/hallucination",
    tags=["Module 1 - Hallucination Reduction"]
)

PROMPT_VERSION = "v5_structured"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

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
    "/structured",
    response_model=StructuredChatResponse
)
def structured_chat(request: ChatRequest):

    instructions = PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        business_information = json.load(file)

    context = json.dumps(
        business_information,
        indent=2,
        ensure_ascii=False
    )

    structured_result = generate_structured_response(
        question=request.question,
        instructions=instructions,
        context=context,
        output_schema=NovaStoreStructuredAnswer
    )

    return StructuredChatResponse(
        question=request.question,
        result=structured_result,
        model=OPENAI_MODEL,
        prompt_version=PROMPT_VERSION
    )