"""Unit tests for deterministic RAG evaluation metrics."""

import unittest

from rag_eval_gate.metrics import (
    answer_relevance_score,
    citation_accuracy_score,
    faithfulness_score,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class TestRetrievalMetrics(unittest.TestCase):
    def test_recall_and_precision_at_k(self) -> None:
        retrieved = ["d1", "d2", "d3", "d4"]
        expected = ["d2", "d4"]
        self.assertAlmostEqual(recall_at_k(retrieved, expected, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(retrieved, expected, 4), 1.0)
        self.assertAlmostEqual(precision_at_k(retrieved, expected, 2), 0.5)
        self.assertAlmostEqual(precision_at_k(retrieved, expected, 4), 0.5)

    def test_mrr(self) -> None:
        self.assertAlmostEqual(mean_reciprocal_rank(["a", "b", "c"], ["b"]), 0.5)
        self.assertAlmostEqual(mean_reciprocal_rank(["a", "b", "c"], ["z"]), 0.0)

    def test_ndcg(self) -> None:
        score = ndcg_at_k(["a", "b", "c"], ["a", "b"], 3)
        self.assertAlmostEqual(score, 1.0)
        lower = ndcg_at_k(["x", "a", "b"], ["a", "b"], 3)
        self.assertLess(lower, 1.0)
        self.assertGreater(lower, 0.0)


class TestGenerationMetrics(unittest.TestCase):
    def test_faithfulness_grounded_vs_hallucinated(self) -> None:
        contexts = ["FastAPI uses Pydantic v2 for request validation and serialization."]
        grounded = "FastAPI relies on Pydantic v2 for request validation."
        hallucinated = "Django uses SQLAlchemy for GraphQL schema stitching."
        self.assertGreater(faithfulness_score(grounded, contexts), 0.8)
        self.assertLess(faithfulness_score(hallucinated, contexts), 0.2)

    def test_citation_accuracy(self) -> None:
        contexts = [
            "Refunds are allowed within 14 days.",
            "Support hours are 9am to 5pm UTC.",
        ]
        good = "Refunds are allowed within 14 days [1]."
        bad_index = "Refunds are allowed within 14 days [5]."
        mismatch = "Support hours are 9am to 5pm UTC [1]."
        self.assertAlmostEqual(citation_accuracy_score(good, contexts), 1.0)
        self.assertAlmostEqual(citation_accuracy_score(bad_index, contexts), 0.0)
        self.assertAlmostEqual(citation_accuracy_score(mismatch, contexts), 0.0)

    def test_answer_relevance(self) -> None:
        score = answer_relevance_score(
            "What is the TLS version?",
            "TLS 1.2 or higher is required.",
            "TLS 1.2 or higher.",
        )
        self.assertGreater(score, 0.5)


if __name__ == "__main__":
    unittest.main()
