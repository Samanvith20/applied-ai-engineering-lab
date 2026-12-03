# Module 1 — Hallucination Reduction

## Objective

Understand why LLMs generate false or unsupported information and implement practical engineering techniques to improve factual accuracy, groundedness and response reliability.

## Learning Roadmap

| Lesson | Topic | Status |
|---|---|---|
| 01 | Baseline Hallucination Experiment | Covered |
| 02 | Grounding Using Authoritative Information | Pending |
| 03 | Evidence and Citation Verification | Pending |
| 04 | Abstention and Output Validation | Pending |
| 05 | Evaluation and Results Comparison | Pending |

---

## Lesson 1 — Baseline Hallucination Experiment

### 1. Problem

LLMs do not automatically have access to private, application-specific or current business information.

When required information is unavailable, a model may:

- Generate false information.
- Introduce unsupported assumptions.
- Acknowledge missing knowledge.
- Ask clarifying questions.

### 2. Why Does It Happen?

LLMs generate responses based on learned patterns and the context provided during inference.

They do not automatically verify every generated statement against authoritative business information.

A plausible response is not necessarily a factual response.

### 3. Important Concepts

| Concept | Meaning |
|---|---|
| Hallucination | Generation of false or unsupported information |
| Grounding | Generating responses based on authoritative evidence |
| Source of Truth | Trusted information used to determine factual correctness |
| Abstention | Acknowledging insufficient information instead of inventing an answer |
| Baseline | Initial implementation used to measure future improvements |
| Prompt Versioning | Maintaining different prompt versions for reproducible experiments |

### 4. Practical Implementation

We created a basic AI customer support endpoint for a fictional company called NovaStore.

**Model:** gpt-6-luna

**Prompt:** v1_baseline

**Endpoint:** POST /hallucination/baseline

The model receives customer support instructions and the customer's question, but does not receive authoritative business policies.

### 5. Application Flow

Customer Question → FastAPI Router → Baseline Prompt → Shared LLM Service → LLM Response

### 6. Experiment

Five customer questions were evaluated without providing business context.

The model generally avoided inventing specific business facts but could not answer questions for which correct information existed in our dataset.

The experiment also identified unsupported business assumptions.

### 7. Key Observations

- No confirmed specific factual contradictions were observed in this small sample.
- The model did not blindly accept an incorrect 30-day return policy.
- The model did not invent a customer support phone number.
- Some responses introduced unverified business assumptions.
- None of the three answerable business questions received a complete factual answer.

### 8. Root Cause

The business policies exist in the application but are not supplied to the LLM during inference.

The model cannot reliably answer questions using information it has not received.

### 9. Potential Solutions

| Problem | Solution |
|---|---|
| Missing business knowledge | Context grounding, RAG or tools |
| Incorrect retrieved information | Retrieval optimization |
| Unsupported generated claims | Evidence verification |
| Insufficient information | Abstention or escalation |
| Incorrect calculations | Deterministic application logic |

### 10. Key Takeaways for Revision

1. LLMs generate probable responses, not guaranteed factual responses.
2. Hallucinations include unsupported assumptions, not just invented numbers.
3. Abstention is safer than inventing information, but excessive abstention reduces usefulness.
4. Correctness and groundedness are different properties.
5. Establish a baseline before implementing improvements.
6. Identify the actual root cause before selecting RAG, fine-tuning or other techniques.
7. Evaluate actual responses rather than assuming a model is hallucination-free.

### 11. Implementation Files

- `lesson_01_baseline.py` — Lesson-specific API and baseline logic.
- `../../app/services/llm_service.py` — Reusable LLM execution.
- `../../prompts/customer_support/v1_baseline.txt` — Baseline instructions.
- `../../datasets/business_policy.json` — Authoritative information.

### 12. Experimental Evidence

- [Raw model responses](../../experiments/m01_hallucination/baseline_responses.json)
- [Baseline experiment analysis](../../experiments/m01_hallucination/baseline_analysis.md)

### 13. Limitations

Only five questions were tested. This experiment does not establish the model's general hallucination rate.

### Next Lesson

Grounding — provide authoritative business information to the LLM and compare the results against this baseline.