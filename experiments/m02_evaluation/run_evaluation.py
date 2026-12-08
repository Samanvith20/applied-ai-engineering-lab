
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import PROMPTS_DIR
from app.services.llm_service import (
    generate_response,
    generate_structured_response,
)
from modules.m02_evaluation.schemas import (
    JudgeEvaluation,
    RAGJudgeEvaluation,
)
from modules.m02_evaluation.metrics import calculate_retrieval_metrics
from modules.m02_evaluation.document_loader import load_documents
from modules.m02_evaluation.chunker import chunk_documents
from modules.m02_evaluation.vector_store import (
    index_documents,
    retrieve_documents,
)

EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "m02_evaluation"
PROMPT_DIR = PROMPTS_DIR / "customer_support"


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def run_standard_evaluation():
    input_path = EXPERIMENT_DIR / "generated_responses.json"
    output_path = EXPERIMENT_DIR / "evaluation_results.json"
    judge_prompt = (PROMPT_DIR / "v7_evaluation_judge.txt").read_text(
        encoding="utf-8"
    )

    items = load_json(input_path)
    results = []

    for index, item in enumerate(items, start=1):
        print(f"\n[{index}/{len(items)}] Evaluating {item['id']}")

        try:
            reference = item["reference_answer"]
            if isinstance(reference, dict):
                reference = json.dumps(reference, ensure_ascii=False)

            judge_input = f"""
Customer Question:
{item['question']}

Reference Answer:
{reference}

Generated Answer:
{item['generated_answer']}
"""
            evaluation = generate_structured_response(
                question=judge_input,
                instructions=judge_prompt,
                context=item["context"],
                output_schema=JudgeEvaluation,
            )

            result = {
                "id": item["id"],
                "model": item["model"],
                "generated_answer": item["generated_answer"],
                "evaluation": evaluation.model_dump(mode="json"),
                "status": "success",
            }

            print(
                f"Correctness: {evaluation.correctness_score}/5 | "
                f"Groundedness: {evaluation.groundedness_score}/5 | "
                f"Completeness: {evaluation.completeness_score}/5"
            )

        except Exception as error:
            result = {
                "id": item["id"],
                "status": "failed",
                "error": str(error),
            }
            print(f"Failed: {error}")

        results.append(result)
        save_json(output_path, results)

    successful = [r for r in results if r["status"] == "success"]
    print("\nStandard evaluation complete")
    print(f"Successful: {len(successful)}/{len(results)}")
    print(f"Results: {output_path}")


def run_rag_evaluation(top_k):
    dataset_path = PROJECT_ROOT / "datasets" / "m02_evaluation" / "retrieval_test_cases.json"
    output_path = EXPERIMENT_DIR / "rag_evaluation_results.json"

    app_prompt = (PROMPT_DIR / "v6_evaluation_app.txt").read_text(
        encoding="utf-8"
    )
    judge_prompt = (PROMPT_DIR / "v8_rag_evaluation_judge.txt").read_text(
        encoding="utf-8"
    )

    documents = load_documents()
    chunks = chunk_documents(documents)
    print(f"Loaded {len(documents)} documents and created {len(chunks)} chunks.")

    print(f"Indexed chunks in ChromaDB: {index_documents(chunks)}")

    dataset = load_json(dataset_path)
    results = []

    for index, case in enumerate(dataset["test_cases"], start=1):
        print(f"\n[{index}/{len(dataset['test_cases'])}] Evaluating {case['id']}")

        try:
            retrieved = retrieve_documents(case["question"], top_k=top_k)

            context = "\n\n".join(
                document["content"] for document in retrieved
            )

            retrieval_metrics = calculate_retrieval_metrics(
                retrieved_documents=retrieved,
                relevant_documents=case["relevant_documents"],
            )

            answer = generate_response(
                question=case["question"],
                instructions=app_prompt,
                context=context,
            )

            judge_input = f"""
Customer Question:
{case['question']}

Retrieved Context:
{context}

Generated Answer:
{answer}
"""
            evaluation = generate_structured_response(
                question=judge_input,
                instructions=judge_prompt,
                context=context,
                output_schema=RAGJudgeEvaluation,
            )

            result = {
                "id": case["id"],
                "question": case["question"],
                "retrieved_documents": [
                    {
                        "source": document["metadata"]["source"],
                        "distance": document["distance"],
                    }
                    for document in retrieved
                ],
                "retrieval_evaluation": retrieval_metrics,
                "generated_answer": answer,
                "generation_evaluation": evaluation.model_dump(mode="json"),
                "status": "success",
            }

            print(
                f"Precision@K: {retrieval_metrics['precision_at_k']:.2f} | "
                f"Recall@K: {retrieval_metrics['recall_at_k']:.2f}"
            )
            print(
                f"Faithfulness: {evaluation.faithfulness_score}/5 | "
                f"Answer Relevancy: {evaluation.answer_relevancy_score}/5"
            )

        except Exception as error:
            result = {
                "id": case["id"],
                "status": "failed",
                "error": str(error),
            }
            print(f"Failed: {error}")

        results.append(result)
        save_json(output_path, results)

    successful = [r for r in results if r["status"] == "success"]
    print("\nRAG evaluation complete")
    print(f"Successful: {len(successful)}/{len(results)}")
    print(f"Results: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="M02 Evaluation Pipeline")
    parser.add_argument(
        "--mode",
        choices=["standard", "rag"],
        required=True,
        help="Choose standard LLM evaluation or RAG evaluation",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of documents to retrieve in RAG mode",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    if args.mode == "standard":
        run_standard_evaluation()
    else:
        run_rag_evaluation(args.top_k)


if __name__ == "__main__":
    main()
