
def calculate_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    total = tp + fp + fn + tn

    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0
    )

    return {
        "accuracy": round(accuracy * 100, 2),
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "f1_score": round(f1 * 100, 2),
    }


def calculate_retrieval_metrics(
    retrieved_documents: list[dict],
    relevant_documents: list[str],
) -> dict:
    """Calculate Precision@K and Recall@K from retrieved document metadata."""
    retrieved_sources = [
        document["metadata"]["source"]
        for document in retrieved_documents
    ]

    relevant_retrieved = [
        source
        for source in retrieved_sources
        if source in relevant_documents
    ]

    precision = (
        len(relevant_retrieved) / len(retrieved_sources)
        if retrieved_sources else 0
    )
    recall = (
        len(set(relevant_retrieved)) / len(set(relevant_documents))
        if relevant_documents else 0
    )

    return {
        "retrieved_sources": retrieved_sources,
        "relevant_retrieved": relevant_retrieved,
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
    }

def calculate_confusion_counts(
    actual_labels: list[str],
    predicted_labels: list[str],
    positive_label: str = "spam"
) -> dict:

    if len(actual_labels) != len(predicted_labels):
        raise ValueError(
            "Actual and predicted labels must have the same length"
        )

    if not actual_labels:
        raise ValueError("Evaluation data cannot be empty")

    tp = fp = fn = tn = 0

    for actual, predicted in zip(actual_labels, predicted_labels):

        if actual == positive_label and predicted == positive_label:
            tp += 1

        elif actual != positive_label and predicted == positive_label:
            fp += 1

        elif actual == positive_label and predicted != positive_label:
            fn += 1

        else:
            tn += 1

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }



if __name__ == "__main__":

    actual_labels = [
        "spam",
        "spam",
        "spam",
        "normal",
        "normal"
    ]

    predicted_labels = [
        "spam",
        "normal",
        "spam",
        "spam",
        "normal"
    ]

    counts = calculate_confusion_counts(
        actual_labels,
        predicted_labels
    )

    print("Confusion Matrix Counts")
    print(counts)

    results = calculate_metrics(**counts)

    print("\nEvaluation Results")

    for metric, score in results.items():
        print(f"{metric}: {score}%")

