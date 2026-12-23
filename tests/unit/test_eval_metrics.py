from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

from radar.evals.metrics import (
    citation_validity,
    is_refusal,
    mean,
    mrr,
    ndcg_at_k,
    percentile,
    recall_at_k,
    refusal_correctness,
    routing_accuracy,
)
from radar.models import RunRecord


def _run(answer: str, intent: str | None = "search") -> RunRecord:
    return RunRecord(
        run_id="r",
        thread_id="t",
        variant="graph",
        question="q",
        answer=answer,
        intent=intent,
        model="m",
        created_at=datetime(2024, 6, 1, tzinfo=UTC),
        total_ms=1.0,
    )


def test_recall_at_k_counts_expected_in_top_k() -> None:
    # expected {a, c, z}; top-5 of [a, b, c, d, e, z] holds a and c -> 2/3
    assert recall_at_k(["a", "b", "c", "d", "e", "z"], {"a", "c", "z"}, k=5) == pytest.approx(2 / 3)
    assert recall_at_k(["z"], ["z"], k=5) == 1.0
    assert recall_at_k([], ["z"], k=5) == 0.0


def test_recall_ignores_duplicate_retrievals() -> None:
    # duplicates must not push a relevant doc out of the top-k window
    assert recall_at_k(["a", "a", "a", "a", "a", "b"], {"b"}, k=2) == 1.0


def test_mrr_is_reciprocal_rank_of_first_hit() -> None:
    assert mrr(["x", "y", "a"], {"a", "y"}) == pytest.approx(1 / 2)
    assert mrr(["a"], {"a"}) == 1.0
    assert mrr(["x"], {"a"}) == 0.0


def test_ndcg_hand_computed() -> None:
    # relevant at ranks 1 and 3; 2 expected docs
    # DCG = 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5 ; IDCG = 1 + 1/log2(3)
    expected = 1.5 / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "x", "b", "y"], {"a", "b"}, k=5) == pytest.approx(expected)
    assert ndcg_at_k(["a", "b"], {"a", "b"}, k=5) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], {"a"}, k=5) == 0.0


def test_ndcg_ideal_is_capped_at_k() -> None:
    # 7 expected docs, k=5, all five retrieved are relevant -> perfect score
    assert ndcg_at_k(list("abcde"), set("abcdefg"), k=5) == pytest.approx(1.0)


@pytest.mark.parametrize("fn", [recall_at_k, mrr, ndcg_at_k])
def test_retrieval_metrics_reject_empty_expected(fn) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        fn(["a"], set())


def test_routing_accuracy() -> None:
    assert routing_accuracy(
        [("search", "search"), ("stats", "search"), ("lookup", "lookup")]
    ) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        routing_accuracy([])


def test_citation_validity() -> None:
    assert citation_validity(["a", "b", "b", "c"], {"a", "b"}) == pytest.approx(2 / 3)
    assert citation_validity([], {"a"}) is None


@pytest.mark.parametrize(
    ("answer", "intent", "expected"),
    [
        ("The knowledge base has insufficient evidence to answer this.", "search", True),
        ("Sorry, that is out of scope for Research Radar.", "search", True),
        ("I can't answer that from the indexed papers.", "search", True),
        ("Anything at all", "out_of_scope", True),
        ("RAG mixes retrieval and generation [2406.00001].", "search", False),
    ],
)
def test_is_refusal(answer: str, intent: str, expected: bool) -> None:
    assert is_refusal(_run(answer, intent)) is expected


def test_refusal_correctness() -> None:
    assert refusal_correctness(True, True) == 1.0
    assert refusal_correctness(False, False) == 1.0
    assert refusal_correctness(True, False) == 0.0


def test_percentile_linear_interpolation() -> None:
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    # 1..20: position 0.95*19 = 18.05 -> 19 + 0.05 * (20 - 19)
    assert percentile([float(i) for i in range(20, 0, -1)], 95) == pytest.approx(19.05)
    assert percentile([7.0], 95) == 7.0
    assert percentile([1, 9], 0) == 1 and percentile([1, 9], 100) == 9
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_mean() -> None:
    assert mean([1.0, 2.0]) == 1.5
    assert mean([]) is None
