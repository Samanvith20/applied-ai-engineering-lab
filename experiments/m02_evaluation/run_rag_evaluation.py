
import json
import sys
from pathlib import Path

# Direct execution makes ``experiments/m02_evaluation`` the initial import
# location. Add the repository root so the sibling ``app`` and ``modules``
# packages are discoverable.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import PROMPTS_DIR
from app.services.llm_service import (
    generate_response,
    generate_structured_response
)

from modules.m02_evaluation.document_loader import load_documents
from modules.m02_evaluation.chunker import chunk_documents
from modules.m02_evaluation.vector_store import (
    index_documents,
    retrieve_documents
)
from modules.m02_evaluation.schemas import RAGJudgeEvaluation
from modules.m02_evaluation.metrics import calculate_retrieval_metrics


BASE_DIR = PROJECT_ROOT

DATASET_PATH = (
    BASE_DIR
    / "datasets"
    / "m02_evaluation"
    / "retrieval_test_cases.json"
)

RESULT_PATH = (
    BASE_DIR
    / "experiments"
    / "m02_evaluation"
    / "rag_evaluation_results.json"
)

APP_PROMPT_PATH = (
    PROMPTS_DIR
    / "customer_support"
    / "v6_evaluation_app.txt"
)

JUDGE_PROMPT_PATH = (
    PROMPTS_DIR
    / "customer_support"
    / "v8_rag_evaluation_judge.txt"
)

TOP_K = 3


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def evaluate_generation(question, context, answer, judge_prompt):
    judge_input = f"""
Customer Question:
{question}

Retrieved Context:
{context}

Generated Answer:
{answer}
"""

    evaluation = generate_structured_response(
        question=judge_input,
        instructions=judge_prompt,
        context=context,
        output_schema=RAGJudgeEvaluation
    )

    return evaluation.model_dump(mode="json")


def run():
    print("\n========== RAG EVALUATION ==========\n")

    # 1. Load documents
    documents = load_documents()
    print(f"Documents loaded: {len(documents)}")

    # 2. Chunk documents
    chunks = chunk_documents(documents)
    print(f"Chunks generated: {len(chunks)}")

    # 3. Index documents in ChromaDB
    total_indexed = index_documents(chunks)
    print(f"Documents indexed in ChromaDB: {total_indexed}")

    # 4. Load evaluation dataset and prompts
    dataset = load_json(DATASET_PATH)

    app_prompt = APP_PROMPT_PATH.read_text(encoding="utf-8")
    judge_prompt = JUDGE_PROMPT_PATH.read_text(encoding="utf-8")

    results = []

    # 5. Evaluate each test case
    test_cases = dataset["test_cases"]

    for index, case in enumerate(test_cases, start=1):
        print(
            f"\n[{index}/{len(test_cases)}] "
            f"Evaluating {case['id']}"
        )

        try:
            question = case["question"]

            # Retrieve documents
            retrieved = retrieve_documents(
                question=question,
                top_k=TOP_K
            )

            context = "\n\n".join(
                document["content"]
                for document in retrieved
            )

            # Evaluate retrieval
            retrieval_metrics = calculate_retrieval_metrics(
                retrieved_documents=retrieved,
                relevant_documents=case["relevant_documents"]
            )

            # Generate answer
            answer = generate_response(
                question=question,
                instructions=app_prompt,
                context=context
            )

            # Evaluate generated answer
            generation_evaluation = evaluate_generation(
                question=question,
                context=context,
                answer=answer,
                judge_prompt=judge_prompt
            )

            result = {
                "id": case["id"],
                "question": question,
                "retrieved_documents": [
                    {
                        "chunk_id": document["chunk_id"],
                        "source": document["metadata"]["source"],
                        "distance": document["distance"]
                    }
                    for document in retrieved
                ],
                "retrieval_evaluation": retrieval_metrics,
                "generated_answer": answer,
                "generation_evaluation": generation_evaluation,
                "status": "success"
            }

            print(
                "Precision@K:",
                retrieval_metrics["precision_at_k"]
            )
            print(
                "Recall@K:",
                retrieval_metrics["recall_at_k"]
            )
            print(
                "Faithfulness:",
                generation_evaluation["faithfulness_score"],
                "/ 5"
            )
            print(
                "Answer Relevancy:",
                generation_evaluation["answer_relevancy_score"],
                "/ 5"
            )

        except Exception as error:
            result = {
                "id": case["id"],
                "status": "failed",
                "error": str(error)
            }

            print(f"Failed: {error}")

        results.append(result)

        # Save after each case so completed results are preserved.
        save_json(RESULT_PATH, results)

    # 6. Print summary
    successful = [
        result for result in results
        if result["status"] == "success"
    ]

    failed = len(results) - len(successful)

    if successful:
        average_precision = sum(
            result["retrieval_evaluation"]["precision_at_k"]
            for result in successful
        ) / len(successful)

        average_recall = sum(
            result["retrieval_evaluation"]["recall_at_k"]
            for result in successful
        ) / len(successful)

        average_faithfulness = sum(
            result["generation_evaluation"]["faithfulness_score"]
            for result in successful
        ) / len(successful)

        average_relevancy = sum(
            result["generation_evaluation"]["answer_relevancy_score"]
            for result in successful
        ) / len(successful)

        print("\n========== FINAL SUMMARY ==========")
        print(f"Successful cases: {len(successful)}")
        print(f"Failed cases: {failed}")
        print(f"Average Precision@K: {average_precision:.2f}")
        print(f"Average Recall@K: {average_recall:.2f}")
        print(f"Average Faithfulness: {average_faithfulness:.2f}/5")
        print(f"Average Answer Relevancy: {average_relevancy:.2f}/5")

    print(f"\nResults saved to: {RESULT_PATH}")


if __name__ == "__main__":
    run()
