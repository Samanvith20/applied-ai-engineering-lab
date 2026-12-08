
import json
import sys
from pathlib import Path

# Running this file directly sets ``sys.path[0]`` to
# ``experiments/m02_evaluation``. Add the repository root so sibling packages
# such as ``app`` and ``modules`` can be imported.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import PROMPTS_DIR
from app.services.llm_service import generate_structured_response
from modules.m02_evaluation.schemas import JudgeEvaluation


# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

BASE_DIR = PROJECT_ROOT

INPUT_PATH = (
    BASE_DIR
    / "experiments"
    / "m02_evaluation"
    / "generated_responses.json"
)

OUTPUT_PATH = (
    BASE_DIR
    / "experiments"
    / "m02_evaluation"
    / "evaluation_results.json"
)

JUDGE_PROMPT_PATH = (
    PROMPTS_DIR
    / "customer_support"
    / "v7_evaluation_judge.txt"
)


# --------------------------------------------------
# 2. Load generated responses and judge prompt
# --------------------------------------------------

with open(INPUT_PATH, "r", encoding="utf-8") as file:
    generated_responses = json.load(file)

judge_instructions = JUDGE_PROMPT_PATH.read_text(
    encoding="utf-8"
)


# --------------------------------------------------
# 3. Evaluate one generated response
# --------------------------------------------------

def evaluate_response(item):

    reference_answer = item["reference_answer"]

    # Support both text and JSON reference answers
    if isinstance(reference_answer, dict):
        reference_answer = json.dumps(
            reference_answer,
            ensure_ascii=False
        )

    judge_input = f"""
Customer Question:
{item["question"]}

Reference Answer:
{reference_answer}

Generated Answer:
{item["generated_answer"]}
"""

    evaluation = generate_structured_response(
        question=judge_input,
        instructions=judge_instructions,
        context=item["context"],
        output_schema=JudgeEvaluation
    )

    return evaluation


# --------------------------------------------------
# 4. Run evaluation for all test cases
# --------------------------------------------------

evaluation_results = []

print(f"Starting evaluation of {len(generated_responses)} cases\n")

for index, item in enumerate(generated_responses, start=1):

    case_id = item["id"]

    print(f"[{index}/{len(generated_responses)}] Evaluating {case_id}")

    try:
        evaluation = evaluate_response(item)

        result = {
            "id": case_id,
            "model": item["model"],
            "application_prompt_version": item["prompt_version"],
            "generated_answer": item["generated_answer"],
            "evaluation": evaluation.model_dump(mode="json"),
            "evaluation_status": "success"
        }

        print(f"Correctness: {evaluation.correctness_score}/5")
        print(f"Groundedness: {evaluation.groundedness_score}/5")
        print(f"Completeness: {evaluation.completeness_score}/5")

    except Exception as error:

        result = {
            "id": case_id,
            "evaluation_status": "failed",
            "error": str(error)
        }

        print(f"Evaluation failed: {error}")

    evaluation_results.append(result)

    # Save after each case to preserve completed evaluations
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(
            evaluation_results,
            file,
            indent=4,
            ensure_ascii=False
        )


# --------------------------------------------------
# 5. Evaluation summary
# --------------------------------------------------

successful = sum(
    result["evaluation_status"] == "success"
    for result in evaluation_results
)

failed = len(evaluation_results) - successful

print("\n========== EVALUATION SUMMARY ==========")
print(f"Total cases: {len(evaluation_results)}")
print(f"Successful: {successful}")
print(f"Failed: {failed}")
print(f"Results saved to: {OUTPUT_PATH}")
