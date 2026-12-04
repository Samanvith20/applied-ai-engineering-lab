
import json
from pathlib import Path

from app.config import OPENAI_MODEL, PROMPTS_DIR
from app.services.llm_service import generate_response


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT / "datasets" / "business_policy.json"
)

RESPONSES_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "m01_hallucination"
    / "grounded_responses.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "m01_hallucination"
    / "verified_responses.json"
)

PROMPT_PATH = (
    PROMPTS_DIR
    / "customer_support"
    / "v3_groundedness_verifier.txt"
)

PROMPT_VERSION = "v3_groundedness_verifier"


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def parse_verification_response(response_text: str):
    cleaned = response_text.strip()

    # Handle JSON wrapped in Markdown code fences
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1]
        cleaned = cleaned.rsplit("```", 1)[0]

    return json.loads(cleaned)


def verify_responses():
    # Load trusted business information
    business_information = load_json(DATASET_PATH)

    context = json.dumps(
        business_information,
        indent=2,
        ensure_ascii=False
    )

    # Load actual Lesson 2 responses
    grounded_responses = load_json(RESPONSES_PATH)

    # Load verification instructions
    instructions = PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    verified_results = []

    for item in grounded_responses:
        question = item["question"]
        answer = item["answer"]

        verification_input = f"""
Original customer question:
{question}

AI-generated answer:
{answer}
"""

        raw_result = generate_response(
            question=verification_input,
            instructions=instructions,
            context=context
        )

        verification = parse_verification_response(
            raw_result
        )

        verified_results.append({
            "question": question,
            "answer": answer,
            "verification": verification,
            "model": OPENAI_MODEL,
            "prompt_version": PROMPT_VERSION
        })

    # Save verification results
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            verified_results,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(f"Verification completed: {OUTPUT_PATH}")

    for item in verified_results:
        print("\nQuestion:", item["question"])
        print("Status:", item["verification"]["status"])


if __name__ == "__main__":
    verify_responses()
