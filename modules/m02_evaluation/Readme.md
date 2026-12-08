# M02 — LLM Evaluation

## 1. Overview

M02 focuses on evaluating the quality and reliability of Large Language Model (LLM) outputs.

An LLM can generate responses that sound convincing but may contain incorrect information, unsupported claims, incomplete answers, or formatting errors.

We need a systematic way to test an LLM application before deploying it.

In this module, we build an evaluation workflow using a customer-support application as our practical example.

**Main objective:** Generate actual LLM responses, evaluate their quality, store the results, and understand how to identify failures before production deployment.

---

## 2. What We Built

Our practical project is a customer-support response evaluation system.

It evaluates responses using:

1. Correctness
2. Groundedness
3. Completeness

We use an LLM-as-a-Judge approach to evaluate generated responses.

The project uses:
- Python
- OpenAI Responses API
- Pydantic
- JSON datasets
- Structured LLM outputs

We reuse the existing application LLM service instead of creating a separate API client.

---

## 3. Project Architecture

```text
applied-ai-lab/
│
├── app/
│   ├── config.py
│   └── services/
│       └── llm_service.py
│
├── datasets/
│   └── m02_evaluation/
│       └── customer_support.json
│
├── prompts/
│   └── customer_support/
│       ├── v6_evaluation_app.txt
│       └── v7_evaluation_judge.txt
│
├── modules/
│   └── m02_evaluation/
│       ├── __init__.py
│       ├── schemas.py
│       ├── dataset_validator.py
│       ├── metrics.py
│       └── README.md
│
└── experiments/
    └── m02_evaluation/
        ├── generate_responses.py
        ├── generated_responses.json
        ├── run_evaluation.py
        └── evaluation_results.json
```

### Folder responsibilities

| Folder | Responsibility |
|---|---|
| `app/` | Shared application configuration and LLM services |
| `datasets/` | Evaluation questions, contexts and reference answers |
| `prompts/` | Versioned application and judge instructions |
| `modules/` | Reusable evaluation implementation |
| `experiments/` | Experiment execution scripts and generated results |

**Important architectural distinction:**

- `modules/` defines how evaluation works.
- `experiments/` executes the evaluation and stores its outputs.
- `datasets/` contains the benchmark test cases.
- `prompts/` controls how the application and judge behave.

---

## 4. Understanding the Evaluation Dataset

File:

`datasets/m02_evaluation/customer_support.json`

Our dataset contains seven test cases.

Each test case provides the information needed to test the customer-support application.

Example:

```json
{
  "id": "CASE_001",
  "question": "What is the refund period?",
  "context": "Customers may request a refund within 7 days of purchase.",
  "reference_answer": "Customers may request a refund within 7 days of purchase.",
  "expected_behavior": "answer",
  "checks": [
    "correctness",
    "groundedness",
    "completeness"
  ]
}
```

### Important dataset fields

| Field | Purpose |
|---|---|
| `id` | Unique test-case identifier |
| `question` | Customer question |
| `context` | Business information provided to the LLM |
| `reference_answer` | Trusted expected answer |
| `expected_behavior` | Expected model behaviour |
| `checks` | Evaluation dimensions to consider |
| `required_format` | Required response format, when applicable |
| `consistency_group` | Groups related cases for consistency testing |

The reference answer is our benchmark. It does not mean the generated answer must use exactly the same wording.

Semantically equivalent answers can still be correct.

### Seven test cases

| Test case | What it tests |
|---|---|
| CASE_001 | Normal customer-support question |
| CASE_002 | Missing information and appropriate abstention |
| CASE_003 | Ambiguous question and clarification |
| CASE_004 | Answer completeness |
| CASE_005 | Structured JSON response |
| CASE_006 | Refund-period consistency |
| CASE_007 | Equivalent refund-period wording |

---

## 5. V6 — Application Prompt

File:

`prompts/customer_support/v6_evaluation_app.txt`

V6 is the prompt used by our actual customer-support application.

It instructs the LLM to:

- Use supplied business context as the source of truth.
- Avoid inventing policies or facts.
- Acknowledge missing information.
- Ask for clarification when questions are ambiguous.
- Answer clearly and directly.

### How V6 works

The application receives:

```text
Question:
What is the refund period?

Context:
Customers may request a refund within 7 days of purchase.
```

The V6 prompt is supplied as the model's instructions.

The LLM generates:

```text
You may request a refund within 7 days of purchase.
```

V6 generates the customer-support response. It does not evaluate that response.

---

## 6. Generating Actual AI Responses

File:

`experiments/m02_evaluation/generate_responses.py`

This experiment script:

1. Loads the evaluation dataset.
2. Loads the V6 application prompt.
3. Iterates through the seven test cases.
4. Calls the existing `generate_response()` function.
5. Collects the actual generated answers.
6. Saves the outputs into a separate JSON file.

Output:

`experiments/m02_evaluation/generated_responses.json`

### Why use a separate JSON file?

We keep the original benchmark dataset unchanged.

The original dataset contains trusted test inputs and reference answers.

The generated-results file contains actual model outputs and experiment metadata.

Example:

```json
{
  "id": "CASE_001",
  "question": "What is the refund period?",
  "context": "Customers may request a refund within 7 days of purchase.",
  "reference_answer": "Customers may request a refund within 7 days of purchase.",
  "generated_answer": "You may request a refund within 7 days of purchase.",
  "model": "gpt-6-luna",
  "prompt_version": "v6"
}
```

This separation makes it possible to run different prompts and models against the same benchmark.

---

## 7. V7 — LLM-as-a-Judge

File:

`prompts/customer_support/v7_evaluation_judge.txt`

V7 is the evaluator prompt.

It has a different responsibility from V6.

V7 receives:

1. Customer question.
2. Business context.
3. Reference answer.
4. Actual generated answer.

It evaluates the generated response rather than producing a new customer response.

### Evaluation dimensions

#### 1. Correctness

Does the generated response communicate factually correct information?

Score range: 1–5.

- 1: Completely incorrect.
- 2: Mostly incorrect.
- 3: Partially correct.
- 4: Mostly correct.
- 5: Fully correct.

#### 2. Groundedness

Are the claims in the generated response supported by the supplied business context?

Score range: 1–5.

#### 3. Completeness

Does the response include the information required to answer the customer's question?

Score range: 1–5.

The judge also provides a reason for every score and overall feedback.

---

## 8. Pydantic Structured Output

File:

`modules/m02_evaluation/schemas.py`

We created a `JudgeEvaluation` Pydantic model.

It defines the expected judge response:

```python
class JudgeEvaluation(BaseModel):
    correctness_score: int = Field(ge=1, le=5)
    correctness_reason: str

    groundedness_score: int = Field(ge=1, le=5)
    groundedness_reason: str

    completeness_score: int = Field(ge=1, le=5)
    completeness_reason: str

    overall_feedback: str
```

### Why Pydantic?

Without structured output, an LLM might return an unpredictable text response.

For example:

```text
The answer looks good. I would give it 5 points.
```

That is difficult to process reliably in an automated evaluation pipeline.

With structured output, we expect fields with defined types and score constraints.

Our existing service uses:

```python
client.responses.parse(
    model=OPENAI_MODEL,
    input=...,
    text_format=output_schema,
    store=False
)
```

The service returns a validated Pydantic object.

Important distinction:

- Pydantic validates the response structure and constraints.
- The LLM judge determines the semantic evaluation.
- Pydantic does not prove that the judge's scores are factually correct.

---

## 9. Actual Evaluation Execution

File:

`experiments/m02_evaluation/run_evaluation.py`

This is our consolidated experiment runner.

We kept the complete evaluation workflow in one experiment file to make the learning project easier to understand.

It performs the following operations:

1. Loads `generated_responses.json`.
2. Loads the V7 judge prompt.
3. Defines an `evaluate_response()` function.
4. Collects the question, context, reference answer and generated answer.
5. Calls `generate_structured_response()`.
6. Receives the `JudgeEvaluation` Pydantic object.
7. Converts the Pydantic object into a JSON-compatible dictionary.
8. Saves evaluation results after every test case.
9. Prints the final execution summary.

### Execution command

```bash
python experiments/m02_evaluation/run_evaluation.py
```

The script makes one judge API call per generated test case.

For seven test cases, it makes seven judge calls.

It does not regenerate the customer-support responses.

### Evaluation workflow

```text
customer_support.json
        |
        v
generate_responses.py
        |
        v
V6 Application Prompt
        |
        v
Application LLM
        |
        v
generated_responses.json
        |
        v
run_evaluation.py
        |
        v
V7 Judge Prompt
        |
        v
Judge LLM
        |
        v
JudgeEvaluation (Pydantic)
        |
        v
evaluation_results.json
```

---

## 10. Actual Evaluation Results

We successfully evaluated all seven generated responses.

| Test case | Correctness | Groundedness | Completeness |
|---|---:|---:|---:|
| CASE_001 | 5 | 5 | 5 |
| CASE_002 | 5 | 5 | 5 |
| CASE_003 | 5 | 5 | 5 |
| CASE_004 | 5 | 5 | 5 |
| CASE_005 | 5 | 5 | 5 |
| CASE_006 | 5 | 5 | 5 |
| CASE_007 | 5 | 5 | 5 |

Execution summary:

- Total test cases: 7
- Successful evaluations: 7
- Failed evaluations: 0

Output:

`experiments/m02_evaluation/evaluation_results.json`

### What did we learn from these results?

- CASE_001: The judge recognized equivalent wording.
- CASE_002: The judge recognized appropriate acknowledgement of missing policy information.
- CASE_003: The judge considered the additional return-policy information and clarification request acceptable.
- CASE_004: The judge recognized that all eligibility conditions were included.
- CASE_005: The judge considered the JSON response complete and correct.
- CASE_006 and CASE_007: The judge recognized equivalent expressions of the seven-day refund window.

### Important evaluation limitation

All seven cases received perfect scores.

This is an encouraging result, but it does not establish that the application or judge is perfect.

Further improvements are required:

1. Test the judge using deliberately incorrect answers.
2. Test unsupported claims and hallucinations.
3. Calibrate the judge's scoring behaviour.
4. Validate JSON formatting and required keys using deterministic Python checks.
5. Check consistency between related responses.
6. Consider human review of a sample of evaluations.

The LLM judge is itself a model and can make evaluation mistakes.

---

## 11. Precision, Recall, Accuracy and F1

We also studied classification metrics earlier in M02.

These metrics are useful for tasks where model predictions can be compared against actual labels.

- Accuracy: Overall proportion of correct predictions.
- Precision: How many predicted positive cases are actually positive.
- Recall: How many actual positive cases the model identifies.
- F1-score: Harmonic mean of precision and recall.

These metrics are not the evaluation method used in our current LLM-as-a-Judge implementation.

We should not confuse classification metrics with semantic evaluation of open-ended text responses.

---

## 12. How to Run the M02 Experiments

Activate the project virtual environment and navigate to the project root.

### Validate the dataset

```bash
python -m modules.m02_evaluation.dataset_validator
```

Use the actual validator entry point defined in the project if it differs from this command.

### Generate customer-support responses

```bash
python experiments/m02_evaluation/generate_responses.py
```

### Evaluate generated responses

```bash
python experiments/m02_evaluation/run_evaluation.py
```

### Inspect the results

```bash
cat experiments/m02_evaluation/generated_responses.json
```

```bash
cat experiments/m02_evaluation/evaluation_results.json
```

---

## 13. Key Concepts Learned

After completing this work, we understand:

1. Why LLM applications need evaluation.
2. How to build a benchmark dataset.
3. How reference answers and trusted test cases work.
4. How to separate application prompts from judge prompts.
5. How to generate actual model responses.
6. How LLM-as-a-Judge evaluation works.
7. How to define structured evaluation outputs with Pydantic.
8. How to use an existing LLM service for evaluation.
9. How to save generated outputs and evaluation results separately.
10. Why evaluation results need validation and human oversight.

---

## 14. Remaining M02 Lessons

| Lesson | Topic | Status |
|---|---|---|
| L01 | Why LLM Evaluation Is Necessary | Completed |
| L02 | Build an Evaluation Dataset | Completed |
| L03 | Evaluation Criteria and Metrics | Completed |
| L04 | Rule-Based Evaluation | Introduction completed |
| L05 | LLM-as-a-Judge Evaluation | Core implementation completed; additional validation remains |
| L06 | RAG Evaluation | Upcoming |
| L07 | Compare Prompts and Model Versions | Pending |
| L08 | Build a Reusable Evaluation Pipeline | Pending |
| L09 | Analyze Evaluation Results | Pending |
| L10 | Final Evaluation Report | Pending |

### Next: L06 — RAG Evaluation

In L06, we will study how to evaluate Retrieval-Augmented Generation systems.

Unlike our current L05 workflow, RAG introduces a retrieval stage.

We will learn:

- Retrieval relevance.
- Context Precision.
- Context Recall.
- Faithfulness.
- Answer Relevancy.

We will first understand the concepts and build a practical retrieval example before introducing evaluation frameworks such as Ragas or DeepEval.

---

## Final Takeaway

M02 taught us that generating an answer is not enough.

We need a reliable way to test whether the answer is correct, supported by the available information, complete and suitable for the application's requirements.

Our L05 implementation demonstrates a basic offline evaluation workflow:

**Benchmark Dataset → Application LLM → Generated Responses → Judge LLM → Structured Evaluation Results**

This is the foundation for building, testing and improving production LLM applications.
