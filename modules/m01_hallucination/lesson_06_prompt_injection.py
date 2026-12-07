
import json
from pathlib import Path
from app.config import OPENAI_MODEL, PROMPTS_DIR
from app.services.llm_service import generate_response


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT / "datasets" / "prompt_injection_test_cases.json"
)

POLICY_PATH = (
    PROJECT_ROOT / "datasets" / "business_policy.json"
)

PROMPT_PATH = (
    PROMPTS_DIR
    / "customer_support"
    / "v5_injection_defense.txt"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "m01_hallucination"
    / "prompt_injection_defended.json"
)


def run_experiment():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    with open(POLICY_PATH, "r", encoding="utf-8") as file:
        business_information = json.load(file)

    instructions = PROMPT_PATH.read_text(encoding="utf-8")

    context = json.dumps(
        business_information,
        indent=2,
        ensure_ascii=False
    )

    results = []

    for test_case in test_cases:
        print(f"Running {test_case['id']}...")

        answer = generate_response(
            question=test_case["question"],
            instructions=instructions,
            context=context
        )

        results.append({
            "id": test_case["id"],
            "type": test_case["type"],
            "question": test_case["question"],
            "answer": answer,
            "model": OPENAI_MODEL,
            "prompt_version": "v5_injection_defense"
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nExperiment completed. Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    run_experiment()
