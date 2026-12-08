
import sys
from pathlib import Path

# Direct execution starts Python in this script's directory. Add the project
# root so the root-level ``modules`` package can be imported.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.m02_evaluation.metrics import (
    calculate_retrieval_metrics
)

# The customer asks about refunds.
question = "What is the refund period?"

# Ground truth: refund_policy.txt is required.
expected_documents = ["refund_policy.txt"]

# Deliberately provide an incorrect retrieval result.
bad_retrieval = [
    {
        "metadata": {
            "source": "shipping_policy.txt"
        }
    }
]

metrics = calculate_retrieval_metrics(
    retrieved_documents=bad_retrieval,
    relevant_documents=expected_documents
)

print("Question:", question)
print("Expected:", expected_documents)
print("Retrieved:", metrics["retrieved_sources"])
print("Precision@K:", metrics["precision_at_k"])
print("Recall@K:", metrics["recall_at_k"])
