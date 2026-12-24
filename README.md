# rag-eval-gate

[![CI](https://github.com/DilshadZm/rag-eval-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/DilshadZm/rag-eval-gate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

A **zero-dependency, deterministic CI/CD quality gate for Retrieval-Augmented Generation (RAG) pipelines**.

Run fast, reproducible retrieval, grounding, citation, and latency checks on every pull request—without needing LLM API keys in CI.

---

## Why `rag-eval-gate`?

Most RAG evaluation frameworks require external LLM judge calls on every commit, which makes CI slow, flaky, and expensive. `rag-eval-gate` gives you a **deterministic baseline gate** in pure Python so you can catch:

- **Retrieval regressions:** `Recall@K`, `Precision@K`, `MRR`, and `NDCG@K`
- **Hallucinated / ungrounded answers:** Sentence-level context faithfulness scoring
- **Broken citations:** Validates bracketed citations (`[1]`, `[2]`) against retrieved context bounds and content
- **Latency regressions:** Enforces `p95_latency_ms` thresholds
- **CI/CD ready:** Returns exit code `0` on pass, `1` on failure, and writes native `$GITHUB_STEP_SUMMARY` Markdown tables

---

## Quickstart

### Install

```bash
pip install git+https://github.com/DilshadZm/rag-eval-gate.git
```

Or locally in editable mode:

```bash
git clone https://github.com/DilshadZm/rag-eval-gate.git
cd rag-eval-gate
pip install -e .
```

### Initialize a config

```bash
rag-eval-gate init
```

This creates `rag-eval.json`:

```json
{
  "top_k": 5,
  "min_pass_rate": 0.85,
  "min_recall_at_k": 0.70,
  "min_mrr": 0.60,
  "min_faithfulness": 0.65,
  "min_answer_relevance": 0.50,
  "min_citation_accuracy": 0.80,
  "max_p95_latency_ms": 2000
}
```

### Run the gate

```bash
rag-eval-gate run examples/sample_dataset.jsonl --config examples/rag-eval.json
```

Example output:

```text
RAG Eval Gate: PASSED
Cases: 3/3 passed (100.0%)
Averages: Recall@K=1.00 | MRR=1.00 | NDCG@K=1.00 | Faithfulness=0.92 | Relevance=0.81 | Citations=1.00
p95 Latency: 510.0 ms
```

---

## Dataset Format (`.jsonl` or `.json`)

Each record represents one RAG query-retrieval-generation trace:

```json
{
  "id": "rag-001",
  "query": "What is the refund window for annual subscriptions?",
  "retrieved_ids": ["doc-refund", "doc-billing"],
  "expected_ids": ["doc-refund"],
  "contexts": [
    "Annual subscriptions are eligible for a full refund within 14 days of purchase."
  ],
  "answer": "Annual subscriptions can be refunded in full within 14 days of purchase [1].",
  "reference_answer": "Full refund within 14 days for annual subscriptions.",
  "latency_ms": 420
}
```

---

## GitHub Actions Integration

```yaml
- name: Run RAG Quality Gate
  run: |
    rag-eval-gate run evals/dataset.jsonl \
      --config rag-eval.json \
      --github-summary
```

---

## Python API

```python
from rag_eval_gate import GateConfig, evaluate_suite, load_dataset

cases = load_dataset("examples/sample_dataset.jsonl")
report = evaluate_suite(cases, GateConfig(min_pass_rate=0.85, max_p95_latency_ms=2000))

if not report.gate_passed:
    raise SystemExit(f"Gate failed: {report.gate_failures}")
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT © 2026 [Dilshad ZM](https://github.com/DilshadZm)
