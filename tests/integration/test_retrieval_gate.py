"""CI retrieval regression gate: own BM25 recall@5 on the frozen corpus.

No LLM and no network. Thresholds come from eval/thresholds.yaml, which
`radar eval set-threshold` writes from the first baseline as
floor(baseline*100 - 5)/100.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from radar.evals.corpus import build_eval_db
from radar.evals.golden import coverage_problems, load_golden, validate_against_corpus
from radar.evals.metrics import RECALL_AT_5
from radar.evals.runner import RetrievalOutcome, evaluate_retrieval, retrieval_systems
from radar.evals.thresholds import load_thresholds
from radar.kb.store import KnowledgeBase

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "eval" / "corpus.jsonl"
GOLDEN = REPO / "eval" / "golden.yaml"
THRESHOLDS = REPO / "eval" / "thresholds.yaml"


@pytest.fixture(scope="module")
def outcome(tmp_path_factory: pytest.TempPathFactory) -> RetrievalOutcome:
    db = tmp_path_factory.mktemp("gate") / "eval.db"
    build_eval_db(CORPUS, db)
    items = load_golden(GOLDEN)
    with KnowledgeBase(db) as kb:
        papers = list(kb.all_papers())
        errors = validate_against_corpus(items, {p.id for p in papers})
        assert not errors, "\n".join(errors)
        with retrieval_systems(kb, papers) as systems:
            return evaluate_retrieval(items, {"bm25": systems["bm25"]})


def test_committed_golden_set_is_complete() -> None:
    items = load_golden(GOLDEN)
    assert 35 <= len(items) <= 50
    assert coverage_problems(items, min_per_type=5) == []


def test_bm25_recall_at_5_meets_gate(outcome: RetrievalOutcome) -> None:
    gate = load_thresholds(THRESHOLDS)["retrieval"]["bm25"][RECALL_AT_5]
    actual = outcome.systems["bm25"][RECALL_AT_5]
    assert actual >= gate, f"bm25 recall@5 {actual:.3f} fell below the gate {gate:.2f}"
