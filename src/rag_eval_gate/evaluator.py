"""Evaluation suite runner and CI quality gate checks."""

from __future__ import annotations

import json
import math
from pathlib import Path

from rag_eval_gate.metrics import (
    answer_relevance_score,
    citation_accuracy_score,
    faithfulness_score,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rag_eval_gate.models import CaseResult, EvalCase, GateConfig, SuiteReport


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Load evaluation cases from a JSONL or JSON file."""
    file_path = Path(path)
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    if file_path.suffix.lower() == ".json":
        records = json.loads(raw)
        if not isinstance(records, list):
            raise ValueError("JSON dataset must be a list of case objects.")
    else:
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]

    cases: list[EvalCase] = []
    for idx, rec in enumerate(records, start=1):
        cases.append(
            EvalCase(
                id=str(rec.get("id", f"case-{idx}")),
                query=str(rec["query"]),
                retrieved_ids=[str(x) for x in rec.get("retrieved_ids", [])],
                expected_ids=[str(x) for x in rec.get("expected_ids", [])],
                contexts=[str(x) for x in rec.get("contexts", [])],
                answer=str(rec.get("answer", "")),
                reference_answer=(
                    str(rec["reference_answer"])
                    if rec.get("reference_answer") is not None
                    else None
                ),
                latency_ms=(
                    float(rec["latency_ms"])
                    if rec.get("latency_ms") is not None
                    else None
                ),
                metadata=dict(rec.get("metadata", {})),
            )
        )
    return cases


def load_gate_config(path: str | Path) -> GateConfig:
    """Load GateConfig from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return GateConfig(
        top_k=int(data.get("top_k", 5)),
        min_pass_rate=float(data.get("min_pass_rate", 0.85)),
        min_recall_at_k=float(data.get("min_recall_at_k", 0.70)),
        min_mrr=float(data.get("min_mrr", 0.60)),
        min_faithfulness=float(data.get("min_faithfulness", 0.65)),
        min_answer_relevance=float(data.get("min_answer_relevance", 0.50)),
        min_citation_accuracy=float(data.get("min_citation_accuracy", 0.80)),
        max_p95_latency_ms=(
            float(data["max_p95_latency_ms"])
            if data.get("max_p95_latency_ms") is not None
            else None
        ),
    )


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil((pct / 100.0) * len(ordered)) - 1
    rank = max(0, min(rank, len(ordered) - 1))
    return ordered[rank]


def evaluate_case(case: EvalCase, config: GateConfig) -> CaseResult:
    """Evaluate a single RAG case against gate thresholds."""
    rec = recall_at_k(case.retrieved_ids, case.expected_ids, config.top_k)
    prec = precision_at_k(case.retrieved_ids, case.expected_ids, config.top_k)
    mrr = mean_reciprocal_rank(case.retrieved_ids, case.expected_ids)
    ndcg = ndcg_at_k(case.retrieved_ids, case.expected_ids, config.top_k)
    faith = faithfulness_score(case.answer, case.contexts)
    rel = answer_relevance_score(case.query, case.answer, case.reference_answer)
    cite = citation_accuracy_score(case.answer, case.contexts)

    failures: list[str] = []
    if rec < config.min_recall_at_k:
        failures.append(f"recall@{config.top_k}={rec:.2f} < {config.min_recall_at_k:.2f}")
    if mrr < config.min_mrr:
        failures.append(f"mrr={mrr:.2f} < {config.min_mrr:.2f}")
    if faith < config.min_faithfulness:
        failures.append(f"faithfulness={faith:.2f} < {config.min_faithfulness:.2f}")
    if rel < config.min_answer_relevance:
        failures.append(f"relevance={rel:.2f} < {config.min_answer_relevance:.2f}")
    if cite < config.min_citation_accuracy:
        failures.append(f"citations={cite:.2f} < {config.min_citation_accuracy:.2f}")

    return CaseResult(
        id=case.id,
        recall_at_k=rec,
        precision_at_k=prec,
        mrr=mrr,
        ndcg_at_k=ndcg,
        faithfulness=faith,
        answer_relevance=rel,
        citation_accuracy=cite,
        latency_ms=case.latency_ms,
        passed=not failures,
        failures=failures,
    )


def evaluate_suite(cases: list[EvalCase], config: GateConfig | None = None) -> SuiteReport:
    """Run evaluation across all cases and determine overall CI gate status."""
    cfg = config or GateConfig()
    if not cases:
        raise ValueError("Cannot evaluate an empty dataset.")

    results = [evaluate_case(c, cfg) for c in cases]
    total = len(results)
    passed_cases = sum(1 for r in results if r.passed)
    pass_rate = passed_cases / total

    latencies = [r.latency_ms for r in results if r.latency_ms is not None]
    p95_latency = _percentile(latencies, 95.0)

    gate_failures: list[str] = []
    if pass_rate < cfg.min_pass_rate:
        gate_failures.append(
            f"Pass rate {pass_rate:.1%} is below threshold {cfg.min_pass_rate:.1%}"
        )
    if (
        cfg.max_p95_latency_ms is not None
        and p95_latency is not None
        and p95_latency > cfg.max_p95_latency_ms
    ):
        gate_failures.append(
            f"p95 latency {p95_latency:.1f}ms exceeds {cfg.max_p95_latency_ms:.1f}ms"
        )

    return SuiteReport(
        total_cases=total,
        passed_cases=passed_cases,
        pass_rate=pass_rate,
        avg_recall_at_k=sum(r.recall_at_k for r in results) / total,
        avg_precision_at_k=sum(r.precision_at_k for r in results) / total,
        avg_mrr=sum(r.mrr for r in results) / total,
        avg_ndcg_at_k=sum(r.ndcg_at_k for r in results) / total,
        avg_faithfulness=sum(r.faithfulness for r in results) / total,
        avg_answer_relevance=sum(r.answer_relevance for r in results) / total,
        avg_citation_accuracy=sum(r.citation_accuracy for r in results) / total,
        p95_latency_ms=p95_latency,
        gate_passed=not gate_failures,
        gate_failures=gate_failures,
        cases=results,
    )
