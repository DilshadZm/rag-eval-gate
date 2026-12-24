"""Unit tests for suite evaluation and CLI."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from rag_eval_gate.cli import main
from rag_eval_gate.evaluator import evaluate_suite, load_dataset, load_gate_config
from rag_eval_gate.models import GateConfig


class TestEvaluatorAndCLI(unittest.TestCase):
    def test_sample_dataset_passes_gate(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cases = load_dataset(root / "examples" / "sample_dataset.jsonl")
        cfg = load_gate_config(root / "examples" / "rag-eval.json")
        report = evaluate_suite(cases, cfg)
        self.assertTrue(report.gate_passed)
        self.assertEqual(report.passed_cases, 3)
        self.assertEqual(report.total_cases, 3)

    def test_cli_json_output_and_failure_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds = tmp_path / "bad.jsonl"
            ds.write_text(
                json.dumps(
                    {
                        "id": "bad-1",
                        "query": "What is the SLA?",
                        "retrieved_ids": ["other"],
                        "expected_ids": ["sla-doc"],
                        "contexts": ["Unrelated context."],
                        "answer": "Guaranteed 99.99% uptime [3].",
                        "latency_ms": 3500,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_file = tmp_path / "report.json"
            exit_code = main(
                [
                    "run",
                    str(ds),
                    "--format",
                    "json",
                    "--output",
                    str(out_file),
                    "--max-p95-ms",
                    "1000",
                ]
            )
            self.assertEqual(exit_code, 1)
            payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertFalse(payload["gate_passed"])
            self.assertEqual(payload["passed_cases"], 0)

    def test_cli_init_creates_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "rag-eval.json"
            exit_code = main(["init", "--path", str(cfg)])
            self.assertEqual(exit_code, 0)
            self.assertTrue(cfg.exists())
            data = json.loads(cfg.read_text(encoding="utf-8"))
            self.assertEqual(data["min_pass_rate"], 0.85)


if __name__ == "__main__":
    unittest.main()
