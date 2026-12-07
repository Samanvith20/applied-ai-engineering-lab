
import json
from pathlib import Path

from pydantic import ValidationError

from modules.m02_evaluation.schemas import EvaluationDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "m02_evaluation"
    / "customer_support.json"
)


def validate_dataset():
    print("\n========== M02 DATASET VALIDATION ==========\n")

    try:
        with DATASET_PATH.open("r", encoding="utf-8") as file:
            raw_data = json.load(file)

        dataset = EvaluationDataset.model_validate(raw_data)

        print("Structural validation : PASS")
        print("Unique IDs             : PASS")
        print("Required fields        : PASS")
        print("Dimension coverage     : PASS")
        print("Consistency groups     : PASS")

        print(f"\nDataset name: {dataset.dataset_name}")
        print(f"Dataset version: {dataset.version}")
        print(f"Total test cases: {len(dataset.test_cases)}")

        print("\nEvaluation dimensions:")

        dimensions = sorted({
            dimension
            for case in dataset.test_cases
            for dimension in case.checks
        })

        for dimension in dimensions:
            count = sum(
                dimension in case.checks
                for case in dataset.test_cases
            )
            print(f"- {dimension}: {count} test cases")

        print("\nHuman reference review: PENDING")
        print("Dataset approval: PENDING")

        return True

    except FileNotFoundError:
        print(f"Dataset not found: {DATASET_PATH}")

    except json.JSONDecodeError as error:
        print(f"Invalid JSON: {error}")

    except ValidationError as error:
        print("\nDataset validation FAILED")
        print(error)

    return False


if __name__ == "__main__":
    validate_dataset()
