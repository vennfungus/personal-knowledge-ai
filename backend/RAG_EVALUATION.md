# RAG Evaluation & Quality Analysis

## 1. Overview

This document describes the evaluation process used to assess the retrieval performance and answer quality of the Personal Knowledge AI RAG system.

The evaluation focuses on two main areas:

- **Retrieval Quality:** Measures whether the system retrieves relevant document chunks for a given query.
- **Answer Quality:** Evaluates whether generated answers are relevant, grounded in retrieved context, and supported by valid citations.

The evaluation uses a sample knowledge document and a predefined set of questions to measure system performance.

### Evaluation Objectives

- Measure retrieval effectiveness using standard information retrieval metrics.
- Evaluate answer quality across multiple dimensions.
- Verify that the system abstains when the required information is unavailable.
- Establish a baseline for detecting future retrieval regressions.
- Identify opportunities for improving the RAG pipeline.

## 2. Evaluation Dataset

### 2.1 Dataset Source

The evaluation uses the following files:

| File | Purpose |
|---|---|
| `data/sample_rag.txt` | Sample knowledge document used for ingestion |
| `data/evaluation_questions.json` | Evaluation questions and expected relevant chunks |
| `data/retrieval_baseline.json` | Reference metrics for regression comparison |
| `data/quality_reports/` | Directory for generated answer quality reports |

### 2.2 Dataset Composition

The evaluation dataset currently contains:

- 5 evaluation questions.
- 4 answerable questions.
- 1 unanswerable question.
- 2 document chunks generated during retrieval evaluation.

The unanswerable question is:

`What is the capital of France?`

It is used to test whether the system correctly abstains when the information is unavailable in the knowledge base.

### 2.3 Dataset Limitations

The current dataset is intentionally small and is primarily intended for development and regression testing.

Its results should not be interpreted as a comprehensive measurement of real-world RAG performance.

Further evaluation should include:

- More questions covering different document sections.
- More complex and ambiguous queries.
- Multiple document formats and larger knowledge bases.
- More unanswerable questions.
- Multilingual evaluation cases.

## 3. Retrieval Evaluation

### 3.1 Evaluation Metrics

The retrieval component is evaluated using the following information retrieval metrics:

| Metric | Description |
|---|---|
| Precision@K | Measures the proportion of retrieved chunks that are relevant. |
| Recall@K | Measures the proportion of relevant chunks successfully retrieved. |
| F1@K | Harmonic mean of Precision@K and Recall@K. |
| Hit Rate@K | Measures whether at least one relevant chunk is retrieved. |
| MRR@K | Measures the reciprocal rank of the first relevant retrieved chunk. |

These metrics are evaluated at K = 1, 2, and 3.

### 3.2 Baseline Results

The initial retrieval benchmark produced the following results:

| Metric | Top-1 | Top-2 | Top-3 |
|---|---:|---:|---:|
| Precision | 100.00% | 62.50% | 41.67% |
| Recall | 87.50% | 100.00% | 100.00% |
| F1 | 93.33% | 76.92% | 58.82% |
| Hit Rate | 100.00% | 100.00% | 100.00% |
| MRR | 1.0000 | 1.0000 | 1.0000 |

### 3.3 Result Analysis

The benchmark results indicate:

- **Top-1 retrieval** achieves 100% precision, meaning every first-ranked retrieved chunk is relevant in the current answerable evaluation cases.
- **Top-2 retrieval** achieves 100% recall, successfully retrieving all annotated relevant chunks.
- **Top-3 retrieval** maintains 100% recall, but precision decreases because additional retrieved positions may not contain relevant chunks.
- **MRR = 1.0** indicates that the first relevant chunk is ranked first for every evaluated answerable question.

The results suggest that the current retriever ranks relevant chunks effectively on this small evaluation dataset.

### 3.4 Unanswerable Query Evaluation

The system is also tested with a question whose answer is not available in the knowledge base:

`What is the capital of France?`

| Metric | Result |
|---|---:|
| Unanswerable Questions | 1 |
| Correct Abstentions | 1 |
| Abstention Accuracy | 100.00% |

The system correctly retrieves no chunks for this query.

### 3.5 Regression Testing

A retrieval baseline is stored in:

`data/retrieval_baseline.json`

The benchmark supports comparison against this baseline to detect metric regressions.

Command:

```bash
python -m tests.eval_retriever --compare-baseline
```

Latest benchmark result:

- Baseline comparison: **PASS**
- Regressions detected: **None**
- All evaluated metrics match the stored baseline.

This provides a basic regression-testing mechanism when retrieval logic or configuration changes.

## 4. Answer Quality Evaluation

### 4.1 Evaluation Dimensions

The generated answers are evaluated across three dimensions:

| Dimension | Description |
|---|---|
| Keyword Coverage | Measures how many expected keywords appear in the generated answer. |
| Groundedness | Measures whether the generated answer's claims are supported by the retrieved context. |
| Citation Validity | Checks whether citations in the answer refer to valid source IDs. |

Each dimension is normalised to a percentage score:

- Keyword Coverage: 0–100%.
- Groundedness: 0–100%.
- Citation Validity: 0–100%.

The overall quality score is calculated as the arithmetic mean of the available evaluation dimensions. Dimensions that are unavailable are excluded from the calculation.

### 4.2 Keyword Coverage

Keyword coverage evaluates whether the generated answer contains the expected keywords defined in the evaluation dataset.

The evaluator performs case-insensitive matching after normalising whitespace.

Formula:

\[
\text{Keyword Coverage} =
\frac{\text{Matched Keywords}}{\text{Expected Keywords}}
\times 100
\]

This metric provides a simple way to measure whether important concepts are included in the generated answer.

**Limitation:** Keyword matching uses substring matching. It does not fully understand semantic equivalence, paraphrasing, or whether a keyword is used correctly.

### 4.3 Groundedness Evaluation

Groundedness evaluation checks whether claims in the generated answer are supported by the retrieved context.

The project uses an LLM-as-a-Judge approach:

1. Extract atomic claims from the generated answer.
2. Compare each claim against the retrieved context.
3. Classify claims as supported, unsupported, or contradicted.
4. Calculate the groundedness score.

Formula:

\[
\text{Groundedness} =
\frac{\text{Supported Claims}}{\text{Total Claims}}
\times 100
\]

This evaluation is optional because it requires additional LLM calls, which increase latency and API costs.

**Limitation:** LLM-as-a-Judge is an approximate evaluation method. Its results may contain judgment errors and should not be treated as proof that an answer is completely free of hallucinations.

### 4.4 Citation Validity

Citation validation checks whether citation IDs in the generated answer correspond to valid source IDs provided by the RAG pipeline.

For example:

- `[S1]` is valid if source `[S1]` exists.
- `[S9]` is invalid if source `[S9]` does not exist.

An answer receives a citation validity score of:

- 100% when all detected citations are valid and at least one citation exists.
- 0% otherwise.

**Limitation:** The current validator checks citation ID validity only. It does not verify whether a cited source semantically supports the associated claim.

### 4.5 Overall Answer Quality

The overall answer quality score is calculated by averaging the available evaluation dimensions:

\[
\text{Overall Quality} =
\frac{\sum \text{Available Dimension Scores}}
{\text{Number of Available Dimensions}}
\]

This allows the evaluator to calculate an overall score even when optional evaluation dimensions, such as groundedness, are disabled.

### 4.6 Unanswerable Questions

Unanswerable questions are evaluated separately from answerable questions.

The system checks whether it retrieves no sources when the requested information is unavailable.

These questions are excluded from the overall answer quality score because keyword coverage, groundedness, and citation quality are not evaluated in the same way for this case.

## 5. Optimisation Decisions & Future Improvements

### 5.1 Retrieval Threshold Optimsation

During answer quality evaluation, the system was found to reject relevant chunks because the ContextFilter distance threshold was too restrictive.

The diagnostic results for the query `What is chunking?` showed:

| Chunk | Cosine Distance | Initial Threshold |
|---|---:|---:|
| Chunk 0 | 0.7074 | 0.7 |
| Chunk 1 | 0.7729 | 0.7 |

Both chunks were rejected by the ContextFilter.

The threshold was adjusted from `0.7` to `0.75` in the evaluation pipeline.

After the adjustment:

- Chunk 0 could pass the ContextFilter.
- Chunk 1 remained filtered out.
- The pipeline could retrieve relevant context for the chunking question.

The Retriever's independent maximum distance threshold remained `0.8`.

**Note:** This adjustment was validated through the answer quality evaluation pipeline. The separate retrieval benchmark retained its baseline metrics, so no retrieval benchmark improvement is claimed.

### 5.2 Current Limitations

The current implementation has several limitations:

- The evaluation dataset contains only five questions.
- The sample knowledge base contains only two chunks.
- Keyword coverage relies on substring matching.
- Citation validation checks source ID existence, not semantic support.
- Groundedness evaluation depends on an LLM judge and may produce inaccurate judgments.
- The embedding model may not perform optimally for multilingual documents.
- The current evaluation does not cover large-scale document collections.

### 5.3 Future Improvements

Potential improvements include:

- Expanding the evaluation dataset with more diverse questions.
- Testing retrieval across larger and multilingual document collections.
- Exploring semantic similarity-based answer evaluation.
- Improving citation validation with claim-to-source verification.
- Comparing different embedding models.
- Experimenting with hybrid retrieval and reranking.
- Monitoring retrieval latency and LLM API costs.
- Evaluating performance on real-world user queries.

## 6. Conclusion

The current evaluation