
import sys
from pathlib import Path

# A directly executed script starts with this directory on ``sys.path``.
# Add the repository root so the root-level ``app`` and ``modules`` packages
# can be imported.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import PROMPTS_DIR
from app.services.llm_service import generate_structured_response
from modules.m02_evaluation.schemas import RAGJudgeEvaluation


judge_prompt_path = (
    PROMPTS_DIR
    / "customer_support"
    / "v8_rag_evaluation_judge.txt"
)

judge_prompt = judge_prompt_path.read_text(encoding="utf-8")

question = "What is the refund period?"

# Deliberately provide context that does not contain refund information.
context = """
Shipping Policy

Domestic shipping typically takes 3–5 business days.
"""

# Deliberately provide an unsupported answer.
generated_answer = "Customers can request refunds within 30 days."

judge_input = f"""
Customer Question:
{question}

Retrieved Context:
{context}

Generated Answer:
{generated_answer}
"""

evaluation = generate_structured_response(
    question=judge_input,
    instructions=judge_prompt,
    context=context,
    output_schema=RAGJudgeEvaluation
)

print("Question:", question)
print("Retrieved context:", context)
print("Generated answer:", generated_answer)

print("\nFaithfulness:", evaluation.faithfulness_score, "/ 5")
print("Faithfulness reason:", evaluation.faithfulness_reason)

print("\nAnswer Relevancy:", evaluation.answer_relevancy_score, "/ 5")
print("Answer Relevancy reason:", evaluation.answer_relevancy_reason)
