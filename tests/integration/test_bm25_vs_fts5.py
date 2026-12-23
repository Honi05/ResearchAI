"""Property-style check: our BM25 ranking agrees with SQLite FTS5's bm25() on the fixture corpus.

The two rankers differ in tokenization (our stemmer vs porter) and in how title weight is applied
(token duplication vs column weight), so exact score equality is not expected; ranking agreement
on topical queries is.
"""

from collections.abc import Iterator

import pytest

from radar.kb.fts_baseline import FTS5Baseline
from radar.kb.store import KnowledgeBase
from radar.models import Paper

QUERIES = [
    "sparse attention transformers",
    "retrieval augmented generation",
    "language model agents tools",
    "reinforcement learning human feedback reward",
    "code generation benchmark",
    "machine translation low-resource",
    "speech recognition streaming",
    "diffusion image synthesis",
    "graph neural networks molecules",
    "quantization 4-bit",
    "LoRA fine-tuning adapters",
    "hallucination detection summaries",
    "chain-of-thought reasoning arithmetic",
    "sentiment analysis reviews",
    "knowledge graph completion",
    "mixture of experts routing",
    "long context window",
    "safety benchmark evaluation",
    "federated learning privacy",
    "language models",
]


@pytest.fixture
def rankers(
    tmp_kb: KnowledgeBase, small_corpus: list[Paper]
) -> Iterator[tuple[KnowledgeBase, FTS5Baseline]]:
    tmp_kb.upsert_papers(small_corpus)
    fts = FTS5Baseline(tmp_kb.all_papers())
    yield tmp_kb, fts
    fts.close()


def _overlap_at_k(a: list[str], b: list[str], k: int = 5) -> float:
    a, b = a[:k], b[:k]
    denom = min(len(a), len(b))
    return len(set(a) & set(b)) / denom if denom else 1.0


@pytest.mark.parametrize("query", QUERIES)
def test_top1_agrees(rankers: tuple[KnowledgeBase, FTS5Baseline], query: str) -> None:
    kb, fts = rankers
    ours = [h.id for h in kb.search(query, k=5)]
    theirs = fts.search(query, k=5)
    assert ours and theirs
    assert ours[0] == theirs[0], f"{query!r}: ours={ours} fts5={theirs}"


def test_mean_overlap_at_5(rankers: tuple[KnowledgeBase, FTS5Baseline]) -> None:
    kb, fts = rankers
    overlaps = [
        _overlap_at_k([h.id for h in kb.search(q, k=5)], fts.search(q, k=5)) for q in QUERIES
    ]
    assert sum(overlaps) / len(overlaps) >= 0.8


def test_every_paper_is_findable_by_its_own_title(
    rankers: tuple[KnowledgeBase, FTS5Baseline], small_corpus: list[Paper]
) -> None:
    kb, fts = rankers
    for paper in small_corpus:
        assert kb.search(paper.title, k=1)[0].id == paper.id
        assert fts.search(paper.title, k=1) == [paper.id]
