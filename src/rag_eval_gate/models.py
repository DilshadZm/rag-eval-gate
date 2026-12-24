"""Data models for rag-eval-gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class EvalCase:
    """A single RAG evaluation test case."""

    id: str
    query: str
    retrieved_ids: list[str]
    expected_ids: list[str]
    contexts: list[str]
    answer: str
    reference_answer: str | None = None
    latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GateConfig:
    """Threshold configuration for the CI quality gate."""

    top_k: int = 5
    min_pass_rate: float = 0.85
    min_recall_at_k: float = 0.70
    min_mrr: float = 0.60
    min_faithfulness: float = 0.65
    min_answer_relevance: float = 0.50
    min_citation_accuracy: float = 0.80
    max_p95_latency_ms: float | None = None


@dataclass(slots=True)
class CaseResult:
    """Evaluation scores and pass/fail status for a single case."""

    id: str
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    faithfulness: float
    answer_relevance: float
    citation_accuracy: float
    latency_ms: float | None
    passed: bool
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SuiteReport:
    """Aggregated evaluation report across all cases."""

    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_recall_at_k: float
    avg_precision_at_k: float
    avg_mrr: float
    avg_ndcg_at_k: float
    avg_faithfulness: float
    avg_answer_relevance: float
    avg_citation_accuracy: float
    p95_latency_ms: float | None
    gate_passed: bool
    gate_failures: list[str]
    cases: list[CaseResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "pass_rate": round(self.pass_rate, 4),
            "avg_recall_at_k": round(self.avg_recall_at_k, 4),
            "avg_precision_at_k": round(self.avg_precision_at_k, 4),
            "avg_mrr": round(self.avg_mrr, 4),
            "avg_ndcg_at_k": round(self.avg_ndcg_at_k, 4),
            "avg_faithfulness": round(self.avg_faithfulness, 4),
            "avg_answer_relevance": round(self.avg_answer_relevance, 4),
            "avg_citation_accuracy": round(self.avg_citation_accuracy, 4),
            "p95_latency_ms": (
                round(self.p95_latency_ms, 2) if self.p95_latency_ms is not None else None
            ),
            "gate_passed": self.gate_passed,
            "gate_failures": self.gate_failures,
            "cases": [c.to_dict() for c in self.cases],
        }
