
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

