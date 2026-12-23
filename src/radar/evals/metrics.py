"""Deterministic evaluation metrics (pure functions, hand-verified in unit tests)."""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Iterable, Sequence

from radar.models import RunRecord

RECALL_AT_5 = "recall@5"
MRR = "mrr"
NDCG_AT_5 = "ndcg@5"
ROUTING = "routing_accuracy"
CITATION_VALIDITY = "citation_validity"
REFUSAL = "refusal_correctness"
CORRECTNESS = "correctness"
FAITHFULNESS = "faithfulness"
ERROR = "error"
JUDGE_ERROR = "judge_error"

REFUSAL_RE = re.compile(
    r"insufficient evidence|not enough (?:evidence|information)"
    r"|out of scope|outside (?:the |my )?scope"
    r"|(?:can ?not|can't|unable to) (?:answer|find)|no relevant (?:papers|results|evidence)"
    r"|(?:do not|don't) (?:know|have (?:enough )?information)",
    re.IGNORECASE,
)


def _dedupe(ids: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(ids))


def recall_at_k(retrieved: Sequence[str], expected: Collection[str], k: int = 5) -> float:
    if not expected:
        raise ValueError("recall@k is undefined without expected ids")
    top = set(_dedupe(retrieved)[:k])
    return len(top & set(expected)) / len(set(expected))


def mrr(retrieved: Sequence[str], expected: Collection[str]) -> float:
    if not expected:
        raise ValueError("MRR is undefined without expected ids")
    for rank, paper_id in enumerate(_dedupe(retrieved), start=1):
        if paper_id in expected:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], expected: Collection[str], k: int = 5) -> float:
    """Binary-relevance nDCG: gain 1 for an expected id, discount log2(rank + 1)."""
    if not expected:
        raise ValueError("nDCG@k is undefined without expected ids")
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, paper_id in enumerate(_dedupe(retrieved)[:k], start=1)
        if paper_id in expected
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(set(expected)), k) + 1))
    return dcg / ideal


def routing_accuracy(pairs: Iterable[tuple[str, str]]) -> float:
    """Fraction of (predicted, expected) pairs that agree."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("routing accuracy needs at least one pair")
    return sum(1 for predicted, expected in pairs if predicted == expected) / len(pairs)


def citation_validity(cited: Sequence[str], allowed: Collection[str]) -> float | None:
    """Share of cited ids that are in `allowed` (retrieved and present in the corpus).
    None when nothing was cited (metric not applicable)."""
    unique = _dedupe(cited)
    if not unique:
        return None
    return sum(1 for c in unique if c in allowed) / len(unique)


def is_refusal(run: RunRecord) -> bool:
    return run.intent == "out_of_scope" or bool(REFUSAL_RE.search(run.answer))


def refusal_correctness(should_refuse: bool, refused: bool) -> float:
    return 1.0 if should_refuse == refused else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolation percentile (same as numpy's default), p in [0, 100]."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0 <= p <= 100:
        raise ValueError("p must be within [0, 100]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None
