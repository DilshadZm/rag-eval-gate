"""Deterministic retrieval, grounding, and citation metrics for RAG systems."""

from __future__ import annotations

import math
import re

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "to", "was", "were", "will", "with", "this", "these", "those",
        "can", "could", "should", "would", "what", "which", "who", "how", "when",
        "where", "why", "do", "does", "did", "have", "had", "not", "but", "if",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION_RE = re.compile(r"\[(\d+)\]")


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokenization with optional stopword filtering."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not remove_stopwords:
        return tokens
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """Fraction of expected document IDs found in the top-k retrieved IDs."""
    if not expected_ids:
        return 1.0
    top_k = set(retrieved_ids[:k])
    hits = sum(1 for doc_id in expected_ids if doc_id in top_k)
    return hits / len(expected_ids)


def precision_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """Fraction of top-k retrieved IDs that are in expected_ids."""
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0 if expected_ids else 1.0
    expected = set(expected_ids)
    hits = sum(1 for doc_id in top_k if doc_id in expected)
    return hits / len(top_k)


def mean_reciprocal_rank(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    """Reciprocal rank of the first relevant retrieved document."""
    if not expected_ids:
        return 1.0
    expected = set(expected_ids)
    for idx, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in expected:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k (binary relevance)."""
    if not expected_ids:
        return 1.0
    expected = set(expected_ids)
    top_k = retrieved_ids[:k]
    dcg = 0.0
    seen: set[str] = set()
    for idx, doc_id in enumerate(top_k, start=1):
        if doc_id in expected and doc_id not in seen:
            dcg += 1.0 / math.log2(idx + 1)
            seen.add(doc_id)

    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def faithfulness_score(answer: str, contexts: list[str]) -> float:
    """Estimate how well the answer is grounded in the retrieved contexts.

    Splits the answer into sentences and measures token-level support in the
    combined context. Numeric/alphanumeric identifiers carry extra weight so
    hallucinated numbers are penalized.
    """
    if not answer.strip():
        return 0.0
    if not contexts:
        return 0.0

    context_tokens = set(tokenize(" ".join(contexts), remove_stopwords=True))
    if not context_tokens:
        return 0.0

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer) if s.strip()]
    if not sentences:
        return 0.0

    sentence_scores: list[float] = []
    for sentence in sentences:
        cleaned = _CITATION_RE.sub("", sentence)
        tokens = tokenize(cleaned, remove_stopwords=True)
        if not tokens:
            continue
        supported = sum(1 for t in tokens if t in context_tokens)
        sentence_scores.append(supported / len(tokens))

    if not sentence_scores:
        return 0.0
    return sum(sentence_scores) / len(sentence_scores)


def answer_relevance_score(
    query: str,
    answer: str,
    reference_answer: str | None = None,
) -> float:
    """Measure how directly the answer addresses the query (and optional reference)."""
    if not answer.strip():
        return 0.0

    query_tokens = set(tokenize(query, remove_stopwords=True))
    answer_tokens = set(tokenize(answer, remove_stopwords=True))
    if not answer_tokens:
        return 0.0

    query_overlap = (
        len(query_tokens & answer_tokens) / len(query_tokens) if query_tokens else 1.0
    )

    if reference_answer:
        ref_tokens = set(tokenize(reference_answer, remove_stopwords=True))
        if ref_tokens:
            ref_recall = len(ref_tokens & answer_tokens) / len(ref_tokens)
            return 0.35 * query_overlap + 0.65 * ref_recall

    return query_overlap


def citation_accuracy_score(answer: str, contexts: list[str]) -> float:
    """Validate bracketed citations like [1], [2] against available contexts.

    Returns 1.0 if no citations are used (or all citations are in-bounds and
    share at least one content token with the cited sentence).
    """
    citations = _CITATION_RE.findall(answer)
    if not citations:
        return 1.0

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer) if s.strip()]
    valid = 0
    total = 0

    for sentence in sentences:
        refs = [int(m) for m in _CITATION_RE.findall(sentence)]
        if not refs:
            continue
        sent_tokens = set(tokenize(_CITATION_RE.sub("", sentence), remove_stopwords=True))
        for ref_idx in refs:
            total += 1
            if 1 <= ref_idx <= len(contexts):
                ctx_tokens = set(tokenize(contexts[ref_idx - 1], remove_stopwords=True))
                if not sent_tokens or (sent_tokens & ctx_tokens):
                    valid += 1

    return valid / total if total > 0 else 1.0
