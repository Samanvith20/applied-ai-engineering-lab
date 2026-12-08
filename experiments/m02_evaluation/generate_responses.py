
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# When this file is run directly, Python adds this directory (rather than the
# repository root) to ``sys.path``.  Add the root so the ``app`` package can
# be imported consistently with ``python -m ...`` invocations.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import DATASETS_DIR, PROMPTS_DIR, OPENAI_MODEL
from app.services.llm_service import generate_response


# Load the evaluation dataset
dataset_path = (
    DATASETS_DIR / "m02_evaluation" / "customer_support.json"
)

with open(dataset_path, "r", encoding="utf-8") as file:
    dataset = json.load(file)


# Load the V6 application prompt
prompt_path = (
    PROMPTS_DIR / "customer_support" / "v6_evaluation_app.txt"
)

instructions = prompt_path.read_text(encoding="utf-8")


results = []

# Generate an answer for every test case
for test_case in dataset["test_cases"]:

    generated_answer = generate_response(
        question=test_case["question"],
        instructions=instructions,
        context=test_case["context"]
    )

    result = {
        "id": test_case["id"],
        "question": test_case["question"],
        "context": test_case["context"],
        "reference_answer": test_case["reference_answer"],
        "generated_answer": generated_answer,
        "model": OPENAI_MODEL,
        "prompt_version": "v6",
        "generated_at": datetime.now(timezone.utc).isoformat()
    }

    results.append(result)

    print(f"\nCompleted: {test_case['id']}")
    print(f"Generated answer: {generated_answer}")


# Save all generated responses
output_path = PROJECT_ROOT / "experiments" / "m02_evaluation" / "generated_responses.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print(f"\nSaved {len(results)} generated responses.")
print(f"Output: {output_path}")
