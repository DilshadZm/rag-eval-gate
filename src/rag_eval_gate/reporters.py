"""Output formatters for terminal, JSON, and GitHub Actions Markdown."""

from __future__ import annotations

import json

from rag_eval_gate.models import SuiteReport


def format_text(report: SuiteReport) -> str:
    """Render a human-readable terminal summary."""
    status = "PASSED" if report.gate_passed else "FAILED"
    lines = [
        f"RAG Eval Gate: {status}",
        f"Cases: {report.passed_cases}/{report.total_cases} passed ({report.pass_rate:.1%})",
        (
            "Averages: "
            f"Recall@K={report.avg_recall_at_k:.2f} | "
            f"MRR={report.avg_mrr:.2f} | "
            f"NDCG@K={report.avg_ndcg_at_k:.2f} | "
            f"Faithfulness={report.avg_faithfulness:.2f} | "
            f"Relevance={report.avg_answer_relevance:.2f} | "
            f"Citations={report.avg_citation_accuracy:.2f}"
        ),
    ]
    if report.p95_latency_ms is not None:
        lines.append(f"p95 Latency: {report.p95_latency_ms:.1f} ms")

    if report.gate_failures:
        lines.append("Gate Failures:")
        for err in report.gate_failures:
            lines.append(f"  - {err}")

    failed_cases = [c for c in report.cases if not c.passed]
    if failed_cases:
        lines.append(f"Failed Cases ({len(failed_cases)}):")
        for case in failed_cases:
            lines.append(f"  - {case.id}: {', '.join(case.failures)}")

    return "\n".join(lines)


def format_json(report: SuiteReport) -> str:
    """Render a machine-readable JSON report."""
    return json.dumps(report.to_dict(), indent=2)


def format_markdown(report: SuiteReport) -> str:
    """Render a Markdown report suitable for GitHub Actions step summaries."""
    badge = "PASS" if report.gate_passed else "FAIL"
    lines = [
        f"## RAG Eval Gate: {badge}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Pass Rate | {report.passed_cases}/{report.total_cases} ({report.pass_rate:.1%}) |",
        f"| Avg Recall@K | {report.avg_recall_at_k:.3f} |",
        f"| Avg MRR | {report.avg_mrr:.3f} |",
        f"| Avg NDCG@K | {report.avg_ndcg_at_k:.3f} |",
        f"| Avg Faithfulness | {report.avg_faithfulness:.3f} |",
        f"| Avg Answer Relevance | {report.avg_answer_relevance:.3f} |",
        f"| Avg Citation Accuracy | {report.avg_citation_accuracy:.3f} |",
    ]
    if report.p95_latency_ms is not None:
        lines.append(f"| p95 Latency | {report.p95_latency_ms:.1f} ms |")

    if report.gate_failures:
        lines.extend(["", "### Gate Failures", ""])
        for err in report.gate_failures:
            lines.append(f"- {err}")

    failed_cases = [c for c in report.cases if not c.passed]
    if failed_cases:
        lines.extend(["", "### Failed Cases", "", "| Case ID | Reasons |", "|---|---|"])
        for case in failed_cases:
            lines.append(f"| `{case.id}` | {'; '.join(case.failures)} |")

    return "\n".join(lines)
