
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


EvaluationDimension = Literal[
    "correctness",
    "relevance",
    "groundedness",
    "completeness",
    "consistency",
    "format_validity",
]

ExpectedBehavior = Literal[
    "answer",
    "abstain",
    "clarify",
    "structured_answer",
]


class RequiredFormat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["json"]
    required_keys: list[str] = Field(min_length=1)
    period_days_type: str | None = None
    policy_type: str | None = None


class EvaluationTestCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    question: str = Field(min_length=1)
    context: str = Field(min_length=1)

    reference_answer: str | dict[str, Any]

    expected_behavior: ExpectedBehavior

    checks: list[EvaluationDimension] = Field(min_length=1)

    consistency_group: str | None = None
    required_format: RequiredFormat | None = None

    @model_validator(mode="after")
    def validate_case(self):
        if self.expected_behavior == "structured_answer":
            if self.required_format is None:
                raise ValueError(
                    "structured_answer requires required_format"
                )

        if "consistency" in self.checks:
            if not self.consistency_group:
                raise ValueError(
                    "Consistency checks require a consistency_group"
                )

        return self


class EvaluationDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str
    version: str
    description: str
    field_definitions: dict[str, str]
    notes: list[str]

    test_cases: list[EvaluationTestCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_dataset(self):
        ids = [case.id for case in self.test_cases]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate test case IDs detected")

        required_dimensions = {
            "correctness",
            "relevance",
            "groundedness",
            "completeness",
            "consistency",
            "format_validity",
        }

        actual_dimensions = {
            dimension
            for case in self.test_cases
            for dimension in case.checks
        }

        missing = required_dimensions - actual_dimensions

        if missing:
            raise ValueError(
                f"Missing evaluation dimensions: {sorted(missing)}"
            )

        groups = {}

        for case in self.test_cases:
            if case.consistency_group:
                groups.setdefault(
                    case.consistency_group, []
                ).append(case.id)

        for group, case_ids in groups.items():
            if len(case_ids) < 2:
                raise ValueError(
                    f"Consistency group '{group}' "
                    "must contain at least two test cases"
                )

        return self






class JudgeEvaluation(BaseModel):
    correctness_score: int = Field(
        ge=1,
        le=5,
        description="How factually correct the generated answer is."
    )
    correctness_reason: str = Field(
        description="Why this correctness score was assigned."
    )

    groundedness_score: int = Field(
        ge=1,
        le=5,
        description="How well the answer is supported by the supplied context."
    )
    groundedness_reason: str = Field(
        description="Why this groundedness score was assigned."
    )

    completeness_score: int = Field(
        ge=1,
        le=5,
        description="How completely the answer addresses the question."
    )
    completeness_reason: str = Field(
        description="Why this completeness score was assigned."
    )

    overall_feedback: str = Field(
        description="A concise summary of the evaluation."
    )



class RAGJudgeEvaluation(BaseModel):
    faithfulness_score: int = Field(ge=1, le=5)
    faithfulness_reason: str

    answer_relevancy_score: int = Field(ge=1, le=5)
    answer_relevancy_reason: str

    overall_feedback: str