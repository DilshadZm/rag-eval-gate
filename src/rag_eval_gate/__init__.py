"""rag-eval-gate: Lightweight CI/CD quality gate for RAG pipelines."""

from rag_eval_gate.evaluator import evaluate_suite, load_dataset, load_gate_config
from rag_eval_gate.models import CaseResult, EvalCase, GateConfig, SuiteReport

__all__ = [
    "CaseResult",
    "EvalCase",
    "GateConfig",
    "SuiteReport",
    "evaluate_suite",
    "load_dataset",
    "load_gate_config",
]

__version__ = "0.1.0"
