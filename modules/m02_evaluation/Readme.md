# M02 — LLM Evaluation

## 1. Overview

An LLM can generate responses that sound convincing but still contain:

- Incorrect information.
- Unsupported claims or hallucinations.
- Incomplete answers.
- Irrelevant information.
- Invalid structured output.
- Inconsistent answers to similar questions.

How do we know whether an LLM application is actually performing well?

We need a systematic way to test its outputs before deploying it to production.

**M02 focuses on evaluating the quality, correctness, groundedness, and reliability of LLM-powered applications.**

We use a customer-support application as our practical example and implement two evaluation workflows:

1. **Standard LLM Evaluation:** Evaluate responses generated directly by an LLM.
2. **RAG Evaluation:** Evaluate both document retrieval and answers generated using retrieved information.

### What we built

A reusable evaluation pipeline that:

1. Loads evaluation datasets.
2. Generates actual LLM responses.
3. Evaluates responses using an LLM-as-a-Judge.
4. Measures retrieval quality in a RAG system.
5. Validates judge outputs using Pydantic.
6. Saves evaluation results as JSON.
7. Tests failure scenarios and identifies limitations.

---

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Implementation language |
| OpenAI Responses API | Response generation and evaluation |
| Pydantic | Structured output validation |
| JSON | Evaluation datasets and results |
| ChromaDB | Persistent vector storage |
| OpenAI Embeddings | Convert text into vector representations |
| Cosine distance | Compare vector similarity |

We reuse the existing application configuration and LLM service instead of creating separate API clients.

---

## 3. Project Architecture

The M02 implementation is organized across the existing project.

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
│       ├── customer_support.json
│       ├── retrieval_test_cases.json
│       └── knowledge_base/
│           ├── refund_policy.txt
│           ├── return_eligibility.txt
│           └── shipping_policy.txt
│
├── prompts/
│   └── customer_support/
│       ├── v6_evaluation_app.txt
│       ├── v7_evaluation_judge.txt
│       └── v8_rag_evaluation_judge.txt
│
├── modules/
│   └── m02_evaluation/
│       ├── __init__.py
│       ├── schemas.py
│       ├── dataset_validator.py
│       ├── metrics.py
│       ├── document_loader.py
│       ├── chunker.py
│       ├── embedding_service.py
│       ├── vector_store.py
│       └── README.md
│
├── experiments/
│   └── m02_evaluation/
│       ├── generate_responses.py
│       ├── generated_responses.json
│       ├── run_evaluation.py
│       ├── evaluation_results.json
│       ├── rag_evaluation_results.json
│       ├── test_document_loader.py
│       ├── test_chunker.py
│       ├── test_embeddings.py
│       ├── test_retrieval_failure.py
│       └── test_generation_failure.py
│
└── data/
    └── chroma/
        └── (Persistent local ChromaDB data)
```

### Folder responsibilities

| Folder | Responsibility |
|---|---|
| `app/` | Shared configuration and LLM services |
| `datasets/` | Evaluation test cases and knowledge-base documents |
| `prompts/` | Application and evaluator instructions |
| `modules/` | Reusable evaluation implementation |
| `experiments/` | Scripts that execute experiments and save results |
| `data/chroma/` | Persistent local vector database |

**Important architectural distinction:**

- `modules/` defines reusable functionality.
- `experiments/` executes workflows using those modules.
- `datasets/` contains the benchmark data.
- `prompts/` defines the behavior of the application and evaluator.

---

# Part A — Standard LLM Evaluation

## 4. Why Do We Need LLM Evaluation?

Consider a customer asking:

"What is the refund period?"

The business policy says:

"Customers may request a refund within 7 days of purchase."

An application might generate:

"Customers can request a refund within 30 days."

The response sounds confident and directly answers the question, but it is incorrect.

Without evaluation, this failure might reach a real customer.

Evaluation helps us identify such problems systematically.

### Main evaluation dimensions

| Dimension | Meaning |
|---|---|
| Correctness | Is the answer factually correct? |
| Groundedness | Are the answer's claims supported by the supplied context? |
| Completeness | Does the answer include the necessary information? |
| Relevance | Does the answer address the actual question? |
| Consistency | Does the application respond consistently to equivalent questions? |
| Format Validity | Does the response follow the required output structure? |

These dimensions describe different aspects of output quality. A response can be relevant but incorrect, or correct but incomplete.

---

## 5. Build an Evaluation Dataset

File:

`datasets/m02_evaluation/customer_support.json`

An evaluation dataset is a collection of test cases used to measure application behavior.

Each test case contains the information needed to evaluate a generated response.

### Example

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
| `context` | Business information supplied to the application |
| `reference_answer` | Trusted expected answer |
| `expected_behavior` | Expected response behavior |
| `checks` | Evaluation dimensions |
| `required_format` | Required output format, when applicable |
| `consistency_group` | Groups related test cases |

**Reference answer does not mean exact wording is required.**

Semantically equivalent answers can still be correct.

### Our seven test cases

| Test case | Scenario |
|---|---|
| CASE_001 | Normal customer-support question |
| CASE_002 | Missing information and appropriate abstention |
| CASE_003 | Ambiguous question and clarification |
| CASE_004 | Answer completeness |
| CASE_005 | Structured JSON response |
| CASE_006 | Refund-period consistency |
| CASE_007 | Equivalent refund-period wording |

### Dataset validation

File:

`modules/m02_evaluation/dataset_validator.py`

We use Pydantic schemas to validate the dataset structure and check:

- Required fields.
- Unique test-case IDs.
- Required evaluation dimensions.
- Valid expected behavior.
- Consistency group requirements.
- Required structured-output configuration.

The validator checks dataset structure. It does not establish that every reference answer is factually correct; that still requires trusted review.

---

## 6. V6 — Application Prompt

File:

`prompts/customer_support/v6_evaluation_app.txt`

V6 is the prompt used by the customer-support application.

Its responsibility is to generate the answer.

It instructs the LLM to:

1. Use supplied business information as the source of truth.
2. Avoid inventing policies or facts.
3. Acknowledge when information is unavailable.
4. Ask for clarification when a question is ambiguous.
5. Answer clearly and directly.

### Example input

```text
Question:
What is the refund period?

Context:
Customers may request a refund within 7 days of purchase.
```

### Generated response

```text
You may request a refund within 7 days of purchase.
```

**V6 generates the application response. It does not evaluate that response.**

---

## 7. Generate Actual LLM Responses

File:

`experiments/m02_evaluation/generate_responses.py`

This experiment script:

1. Loads the evaluation dataset.
2. Reads the V6 application prompt.
3. Iterates through the seven test cases.
4. Calls the shared `generate_response()` function.
5. Collects actual LLM-generated answers.
6. Saves the generated responses separately.

Output:

`experiments/m02_evaluation/generated_responses.json`

### Why separate the generated responses?

We keep the original evaluation dataset unchanged.

The dataset contains trusted test inputs and reference answers.

The generated-results file contains actual model outputs and experiment metadata.

This separation allows us to reuse the same benchmark when testing different prompts or models.

---

## 8. V7 — LLM-as-a-Judge

File:

`prompts/customer_support/v7_evaluation_judge.txt`

LLM-as-a-Judge is an approach where an LLM evaluates the quality of another LLM's response.

Instead of manually reviewing every answer, we provide an evaluator with the information required to assess the generated response.

### What does the judge receive?

1. Customer question.
2. Business context.
3. Reference answer.
4. Generated answer.

The judge evaluates the generated response using three dimensions.

### 1. Correctness

Does the generated response communicate factually correct information?

### 2. Groundedness

Are the claims supported by the supplied business context?

### 3. Completeness

Does the answer contain all the necessary information to address the question?

Each dimension receives a score from 1 to 5, together with a reason.

### Why use an LLM as a judge?

Traditional exact string matching is insufficient for open-ended responses.

For example:

Reference:

"Customers may request a refund within 7 days of purchase."

Generated answer:

"You can request your money back within seven days after purchasing."

The wording differs, but the meaning is equivalent.

An LLM judge can assess semantic meaning rather than requiring identical text.

**Important:** An LLM judge can also make mistakes or be biased. Its scores should be validated against human-reviewed examples.

---

## 9. Pydantic Structured Evaluation Output

File:

`modules/m02_evaluation/schemas.py`

We define a `JudgeEvaluation` Pydantic model.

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

### Why structured output?

Without structured output, an evaluator could return unpredictable text:

```text
The answer looks good. I would give it 5 points.
```

This is difficult to process in an automated pipeline.

With structured output, we define the expected fields and their types.

We reuse the existing `generate_structured_response()` service, which uses the OpenAI Responses API with a Pydantic output schema.

### Important distinction

- The LLM judge evaluates the semantic quality of the response.
- Pydantic validates the output structure and field constraints.
- Pydantic does not prove that the judge's scores are factually correct.

---

## 10. Execute Standard Evaluation

File:

`experiments/m02_evaluation/run_evaluation.py`

The standard evaluation workflow:

1. Loads `generated_responses.json`.
2. Loads the V7 judge prompt.
3. Prepares the question, context, reference answer, and generated answer.
4. Calls `generate_structured_response()`.
5. Receives a validated `JudgeEvaluation` object.
6. Converts the evaluation into JSON-compatible data.
7. Saves results after every test case.
8. Prints the execution summary.

### Standard evaluation architecture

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

### Actual standard evaluation results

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

All seven cases received perfect scores from the LLM judge. This is an encouraging result, but the small dataset and perfect scores mean we should further validate the judge with deliberately incorrect answers and human-reviewed labels.

---

# Part B — RAG Evaluation

## 11. What Is RAG Evaluation?

RAG stands for Retrieval-Augmented Generation.

In a normal LLM application, the model generates an answer based on its instructions and supplied input.

In a RAG application, the system first retrieves relevant information from an external knowledge base. It then passes that information to the LLM to generate an answer.

### RAG architecture

```text
User Question
      |
      v
Retrieve Relevant Documents
      |
      v
Build Context
      |
      v
LLM Generates Answer
      |
      v
Final Response
```

A RAG system has two important parts to evaluate:

**1. Retrieval quality**

Did the system retrieve the correct documents?

**2. Generation quality**

Did the LLM generate a correct, relevant answer using the retrieved information?

A system can generate a good-looking answer even when retrieval is poor. Therefore, evaluating only the final answer is insufficient.

---

## 12. Build the Knowledge Base

Directory:

`datasets/m02_evaluation/knowledge_base/`

We created three sample business-policy documents.

| Document | Information |
|---|---|
| `refund_policy.txt` | Refunds can be requested within 7 days |
| `return_eligibility.txt` | Products must be unused and have a valid purchase receipt |
| `shipping_policy.txt` | Domestic shipping typically takes 3–5 business days |

We also created:

`datasets/m02_evaluation/retrieval_test_cases.json`

This dataset defines questions and the documents expected to be retrieved.

### Example

```json
{
  "id": "RAG_001",
  "question": "What is the refund period?",
  "relevant_documents": [
    "refund_policy.txt"
  ]
}
```

The `relevant_documents` field acts as the expected retrieval ground truth.

---

## 13. Document Loading and Chunking

### Document loading

File:

`modules/m02_evaluation/document_loader.py`

The document loader:

1. Reads `.txt` files from the knowledge-base directory.
2. Extracts the document content.
3. Assigns a document ID.
4. Preserves the original filename as source metadata.

### Chunking

File:

`modules/m02_evaluation/chunker.py`

Chunking divides documents into smaller pieces so that relevant information can be retrieved independently.

For our current small dataset, we create one chunk per document.

Example:

```text
Document: refund_policy.txt

Refund Policy

Customers may request a refund within 7 days of purchase.
```

This gives us three documents and three chunks.

**Why chunking matters:** Large documents can contain many unrelated topics. Smaller chunks allow a retrieval system to identify the specific information needed for a question.

Our one-chunk-per-document approach is appropriate for this small demonstration. Larger knowledge bases generally need a more deliberate chunking strategy.

---

## 14. Embeddings

File:

`modules/m02_evaluation/embedding_service.py`

An embedding converts text into a numerical vector that represents its semantic meaning.

For example:

```text
"What is the refund period?"
```

is converted into a vector representation using:

`text-embedding-3-small`

Our implementation generates embeddings using the OpenAI Embeddings API.

Each document chunk is embedded before indexing.

When a user asks a question, the question is embedded using the same embedding model.

### Why embeddings?

Traditional keyword search looks for matching words.

Vector search compares semantic representations, allowing it to retrieve related information even when the wording is different.

The embedding is not the final answer. It is a numerical representation used to find relevant content.

---

## 15. Vector Database — ChromaDB

File:

`modules/m02_evaluation/vector_store.py`

We use ChromaDB to store and retrieve document embeddings.

### Why ChromaDB?

ChromaDB provides vector storage and similarity search.

We use its persistent local client:

```python
client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)
```

This stores the vector database locally rather than requiring a separately hosted database service.

### Indexing workflow

```text
Knowledge Base Documents
          |
          v
     Document Loader
          |
          v
        Chunking
          |
          v
       Embeddings
          |
          v
       ChromaDB
```

### Retrieval workflow

```text
User Question
      |
      v
Question Embedding
      |
      v
ChromaDB Similarity Search
      |
      v
Top-K Retrieved Chunks
      |
      v
Retrieved Context
```

We use cosine distance to compare vectors.

**Important:** A smaller cosine distance indicates greater similarity. It is not a confidence percentage or a guaranteed probability that the document is relevant.

`top_k` controls how many documents are returned by the retrieval operation.

---

## 16. Retrieval Evaluation

File:

`modules/m02_evaluation/metrics.py`

We calculate two retrieval metrics.

### 1. Precision@K

Precision@K measures how many of the retrieved documents are relevant.

```text
Precision@K =
Relevant Retrieved Documents / Total Retrieved Documents
```

Example:

Expected relevant document:

```text
refund_policy.txt
```

Retrieved documents:

```text
refund_policy.txt
shipping_policy.txt
```

Precision@2:

```text
1 / 2 = 0.50
```

### 2. Recall@K

Recall@K measures how many of the expected relevant documents were retrieved.

```text
Recall@K =
Relevant Retrieved Documents / Total Relevant Documents
```

Example:

Expected relevant documents:

```text
refund_policy.txt
return_eligibility.txt
```

Retrieved documents:

```text
refund_policy.txt
return_eligibility.txt
```

Recall@2:

```text
2 / 2 = 1.00
```

### Important implementation detail

Our current implementation calculates simplified document-level Precision@K and Recall@K by comparing source filenames.

These are useful for our small benchmark, but they are not the full rank-sensitive Context Precision and Context Recall implementations used by frameworks such as Ragas.

---

## 17. RAG Generation Evaluation

Prompt:

`prompts/customer_support/v6_evaluation_app.txt`

The application uses the retrieved documents as context and generates an answer.

We then evaluate that answer using:

`prompts/customer_support/v8_rag_evaluation_judge.txt`

### RAG evaluation dimensions

We define a separate Pydantic schema named `RAGJudgeEvaluation`.

It evaluates two dimensions.

**1. Faithfulness**

Does every factual claim in the generated answer have support in the retrieved context?

**2. Answer Relevancy**

Does the generated answer directly address the customer's question?

Both dimensions receive scores from 1 to 5, together with explanations.

### Important example: Relevant but unfaithful

Question:

"What is the refund period?"

Retrieved context:

"Domestic shipping typically takes 3–5 business days."

Generated answer:

"Customers can request refunds within 30 days."

Possible evaluation:

| Dimension | Score | Reason |
|---|---:|---|
| Faithfulness | 1/5 | The context does not support the 30-day refund claim |
| Answer Relevancy | 5/5 | The answer addresses the refund-period question |

This demonstrates that an answer can be relevant to a question while still being unsupported by the retrieved information.

---

## 18. Complete RAG Evaluation Workflow

The consolidated runner also supports RAG evaluation.

```text
Knowledge Base
      |
      v
Document Loader
      |
      v
Chunking
      |
      v
Embeddings
      |
      v
ChromaDB Indexing
      |
      v
Evaluation Question
      |
      v
Question Embedding
      |
      v
Document Retrieval
      |
      v
Precision@K and Recall@K
      |
      v
Retrieved Context
      |
      v
V6 Application Prompt
      |
      v
Generated Answer
      |
      v
V8 RAG Judge Prompt
      |
      v
Faithfulness and Relevancy
      |
      v
rag_evaluation_results.json
```

The pipeline records retrieval results and generation evaluation separately so that we can identify whether a problem originated in retrieval or answer generation.

---

## 19. Actual RAG Evaluation Results

We evaluated three retrieval test cases.

| Test Case | Precision@3 | Recall@3 | Faithfulness | Answer Relevancy |
|---|---:|---:|---:|---:|
| RAG_001 | 0.33 | 1.00 | 5/5 | 5/5 |
| RAG_002 | 0.33 | 1.00 | 5/5 | 5/5 |
| RAG_003 | 0.67 | 1.00 | 5/5 | 5/5 |
| **Average** | **0.44** | **1.00** | **5/5** | **5/5** |

Execution summary:

- Total test cases: 3
- Successful evaluations: 3
- Failed evaluations: 0
- Average Precision@3: 44.44%
- Average Recall@3: 100%
- Average Faithfulness: 5/5
- Average Answer Relevancy: 5/5

Output:

`experiments/m02_evaluation/rag_evaluation_results.json`

### What do these results tell us?

Recall is 100% because all expected relevant documents were retrieved.

Precision is lower because some retrieved documents were not relevant to the question.

**Why did this happen?**

Our knowledge base contains only three chunks, and we ran the evaluation using:

```bash
--top-k 3
```

Therefore, all three documents were retrieved for every question.

For example, when asking about refunds, the shipping policy is also retrieved even though it is unrelated.

This demonstrates why choosing an appropriate `top_k` matters.

We can experiment with:

```bash
--top-k 2
```

However, the best value should be selected using a representative benchmark rather than assuming that a smaller value is always better.

---

## 20. Failure Experiments

We tested two deliberate failure scenarios to understand how evaluation identifies problems.

### A. Retrieval Failure

File:

`experiments/m02_evaluation/test_retrieval_failure.py`

We deliberately supplied an incorrect retrieval result.

Question:

"What is the refund period?"

Expected document:

`refund_policy.txt`

Retrieved document:

`shipping_policy.txt`

Result:

```text
Precision@K: 0.0
Recall@K: 0.0
```

This confirms that the metric calculation identifies an incorrect retrieval result.

**Limitation:** This experiment manually supplies an incorrect result. It tests the metric calculation, not an actual ChromaDB retrieval failure.

### B. Generation Failure

File:

`experiments/m02_evaluation/test_generation_failure.py`

We deliberately gave the evaluator a context that contained shipping information while the generated answer claimed a 30-day refund period.

Result:

```text
Faithfulness: 1/5
Answer Relevancy: 5/5
```

This confirms the distinction between relevance and groundedness.

The answer is related to the question, but its factual claim is unsupported by the supplied context.

---

# Part C — Metrics and Evaluation Concepts

## 21. Classification Metrics

File:

`modules/m02_evaluation/metrics.py`

We also implemented classification metrics using confusion-matrix counts.

These metrics are useful when model predictions can be compared against actual labels.

| Metric | Meaning |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Of the predicted positive cases, how many were actually positive? |
| Recall | Of the actual positive cases, how many were identified? |
| F1-score | Harmonic mean of precision and recall |

### Formulas

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)

Precision = TP / (TP + FP)

Recall = TP / (TP + FN)

F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

Where:

- TP = True Positive
- TN = True Negative
- FP = False Positive
- FN = False Negative

### Example output from our earlier metric experiment

```text
Accuracy: 78.0%
Precision: 80.0%
Recall: 60.0%
F1-score: 68.57%
```

These metrics measure classification performance. They are not substitutes for semantic evaluation of open-ended LLM responses.

### Three different evaluation concerns

| Evaluation type | What it measures |
|---|---|
| Classification metrics | Correctness of discrete predictions against labels |
| Standard LLM evaluation | Quality of generated responses |
| RAG evaluation | Retrieval quality and generated-answer quality |

Understanding this distinction is important when selecting evaluation metrics for an AI application.

---

# Part D — Running the Complete M02 Pipeline

## 22. Environment Setup

From the project root:

```bash
cd ~/Desktop/applied-ai-lab

source .venv/bin/activate
```

Ensure the project environment has the required dependencies and configured environment variables.

The `.env` file should contain your configured OpenAI API key and model. Never commit this file to Git.

## 23. Run Dataset Validation

```bash
python -m modules.m02_evaluation.dataset_validator
```

Use the actual validator entry point defined in the project if it differs from this command.

The dataset should pass its structural, uniqueness, required-field, dimension-coverage, and consistency checks.

## 24. Generate Standard Application Responses

```bash
python experiments/m02_evaluation/generate_responses.py
```

This calls the application LLM and generates responses for the seven standard evaluation cases.

Output:

`generated_responses.json`

## 25. Run Standard LLM Evaluation

```bash
python experiments/m02_evaluation/run_evaluation.py --mode standard
```

This evaluates the previously generated responses using the V7 judge prompt.

Output:

`evaluation_results.json`

## 26. Run RAG Evaluation

```bash
python experiments/m02_evaluation/run_evaluation.py --mode rag --top-k 3
```

This runs document loading, chunking, embedding generation, ChromaDB indexing, retrieval, answer generation, and judge evaluation.

Output:

`rag_evaluation_results.json`

You can change the number of retrieved documents:

```bash
python experiments/m02_evaluation/run_evaluation.py --mode rag --top-k 2
```

### Why are there two modes?

We have two different evaluation workflows:

- `standard` evaluates already generated customer-support responses.
- `rag` evaluates both document retrieval and the answers generated from retrieved documents.

They share the same runner and reusable evaluation modules, but use different datasets, prompts, and evaluation schemas.

---

## 27. Important Output Files

| File | Purpose |
|---|---|
| `generated_responses.json` | Actual application-generated answers |
| `evaluation_results.json` | Standard LLM judge results |
| `rag_evaluation_results.json` | Retrieval and RAG generation results |
| `data/chroma/` | Persistent local vector database |

The evaluation runner saves results after each test case so that completed evaluations are preserved if a later case fails.

---

## 28. Important Limitations and Production Improvements

Our implementation demonstrates the core evaluation workflow. It is not yet a complete production evaluation platform.

### Current limitations

1. The datasets are small and need more diverse test cases.
2. LLM-as-a-Judge scores need calibration against human-reviewed examples.
3. The retrieval metrics use source-filename matching and do not fully evaluate ranking quality.
4. The knowledge base contains only three chunks.
5. The failure experiments test metric and judge behavior, rather than full production recovery scenarios.
6. Retrieval quality is measured but is not yet used as a gate before answer generation.
7. Structured output should also be checked using deterministic application-level validation where required.

### Potential improvements

- Expand the benchmark dataset.
- Add human-reviewed evaluation labels.
- Introduce retrieval thresholds and appropriate abstention behavior.
- Experiment with chunk sizes and `top_k`.
- Add deterministic JSON and business-rule validation.
- Test prompt and model changes against the same benchmark.
- Track evaluation scores over time.
- Add evaluation dashboards and automated regression testing.

---

## 29. M02 Learning Checklist

| Lesson | Topic | Status |
|---|---|---|
| L01 | Why LLM Evaluation Is Necessary | Completed |
| L02 | Build an Evaluation Dataset | Completed |
| L03 | Evaluation Criteria and Metrics | Completed |
| L04 | Rule-Based Evaluation | Introduction completed |
| L05 | LLM-as-a-Judge Evaluation | Core implementation completed |
| L06 | RAG Evaluation | Completed |
| L07 | Compare Prompts and Model Versions | Intentionally skipped |
| L08 | Reusable Evaluation Pipeline | Consolidated into one runner |
| L09 | Analyze Evaluation Results | Covered through result analysis |
| L10 | Final Evaluation Report | Documented in this README |

---

## 30. Key Concepts to Remember

| Concept | Remember |
|---|---|
| Evaluation Dataset | A collection of benchmark test cases |
| Reference Answer | A trusted answer used for comparison |
| Application Prompt | Instructions used to generate an answer |
| Judge Prompt | Instructions used to evaluate an answer |
| LLM-as-a-Judge | An LLM evaluating another LLM's output |
| Pydantic | Validates structured output and field constraints |
| Embedding | Numerical representation of text |
| Vector Database | Stores vectors and supports similarity retrieval |
| Chunking | Divides documents into retrievable pieces |
| Precision@K | Proportion of retrieved documents that are relevant |
| Recall@K | Proportion of expected relevant documents retrieved |
| Faithfulness | Whether generated claims are supported by retrieved context |
| Answer Relevancy | Whether an answer addresses the question |
| Classification Metrics | Measure predictions against actual labels |

---

## Final Takeaway

**Generating an LLM response is not enough. We must measure whether it is reliable.**

M02 demonstrates two complementary evaluation workflows:

**Standard LLM Evaluation**

Benchmark Dataset → Application LLM → Generated Responses → Judge LLM → Evaluation Results

**RAG Evaluation**

Knowledge Base → Chunking → Embeddings → Vector Retrieval → Retrieval Metrics → Answer Generation → Judge Evaluation

The key lesson is that we must evaluate both the quality of the generated answer and, when using RAG, the quality of the information supplied to the model.

This forms the foundation for testing, improving, and deploying reliable AI applications.