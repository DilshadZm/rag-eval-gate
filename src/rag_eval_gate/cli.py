"""Command-line interface for rag-eval-gate."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rag_eval_gate.evaluator import evaluate_suite, load_dataset, load_gate_config
from rag_eval_gate.models import GateConfig
from rag_eval_gate.reporters import format_json, format_markdown, format_text


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-eval-gate",
        description="Deterministic CI/CD quality gate for RAG pipelines.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Evaluate a RAG dataset against gate thresholds.")
    run_p.add_argument("dataset", help="Path to JSONL or JSON evaluation dataset.")
    run_p.add_argument("--config", help="Optional path to rag-eval.json config.")
    run_p.add_argument("--top-k", type=int, help="Override top_k for retrieval metrics.")
    run_p.add_argument("--min-pass-rate", type=float, help="Minimum case pass rate (0-1).")
    run_p.add_argument("--min-recall", type=float, help="Minimum Recall@K per case.")
    run_p.add_argument("--min-mrr", type=float, help="Minimum MRR per case.")
    run_p.add_argument("--min-faithfulness", type=float, help="Minimum faithfulness score.")
    run_p.add_argument("--min-relevance", type=float, help="Minimum answer relevance score.")
    run_p.add_argument("--min-citations", type=float, help="Minimum citation accuracy score.")
    run_p.add_argument("--max-p95-ms", type=float, help="Maximum allowed p95 latency in ms.")
    run_p.add_argument(
        "--format",
        choices=("text", "json", "markdown"),
        default="text",
        help="Output format.",
    )
    run_p.add_argument("--output", help="Optional file path to write the report.")
    run_p.add_argument(
        "--github-summary",
        action="store_true",
        help="Append Markdown report to $GITHUB_STEP_SUMMARY when running in GitHub Actions.",
    )

    init_p = sub.add_parser("init", help="Create a starter rag-eval.json config.")
    init_p.add_argument(
        "--path",
        default="rag-eval.json",
        help="Destination path for the starter config.",
    )
    return parser


def _cmd_init(path: str) -> int:
    target = Path(path)
    if target.exists():
        print(f"Config already exists: {target}", file=sys.stderr)
        return 1
    starter = {
        "top_k": 5,
        "min_pass_rate": 0.85,
        "min_recall_at_k": 0.70,
        "min_mrr": 0.60,
        "min_faithfulness": 0.65,
        "min_answer_relevance": 0.50,
        "min_citation_accuracy": 0.80,
        "max_p95_latency_ms": 2000,
    }
    target.write_text(json.dumps(starter, indent=2) + "\n", encoding="utf-8")
    print(f"Created {target}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_gate_config(args.config) if args.config else GateConfig()
    if args.top_k is not None:
        cfg.top_k = args.top_k
    if args.min_pass_rate is not None:
        cfg.min_pass_rate = args.min_pass_rate
    if args.min_recall is not None:
        cfg.min_recall_at_k = args.min_recall
    if args.min_mrr is not None:
        cfg.min_mrr = args.min_mrr
    if args.min_faithfulness is not None:
        cfg.min_faithfulness = args.min_faithfulness
    if args.min_relevance is not None:
        cfg.min_answer_relevance = args.min_relevance
    if args.min_citations is not None:
        cfg.min_citation_accuracy = args.min_citations
    if args.max_p95_ms is not None:
        cfg.max_p95_latency_ms = args.max_p95_ms

    cases = load_dataset(args.dataset)
    report = evaluate_suite(cases, cfg)

    if args.format == "json":
        rendered = format_json(report)
    elif args.format == "markdown":
        rendered = format_markdown(report)
    else:
        rendered = format_text(report)

    print(rendered)

    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")

    if args.github_summary:
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_path:
            with Path(summary_path).open("a", encoding="utf-8") as fh:
                fh.write(format_markdown(report) + "\n")

    return 0 if report.gate_passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "init":
        return _cmd_init(args.path)
    if args.command == "run":
        return _cmd_run(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
