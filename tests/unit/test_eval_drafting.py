from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from radar.evals.drafting import DEFAULT_MIX, allocate_types, draft_golden
from radar.evals.golden import GOLDEN_TYPES, parse_golden
from radar.evals.langsmith_sync import golden_examples, recall_evaluator, sync_golden_dataset
from radar.testing.fakes import sample_paper

PAPER = sample_paper(
    "2406.00001", "RAG survey", "We survey retrieval augmented generation.", ["cs.CL"]
)


def _json_model(*payloads: dict[str, Any]) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=json.dumps(p)) for p in payloads]))


def test_allocate_types() -> None:
    assert allocate_types(40) == DEFAULT_MIX
    for n in (1, 7, 13, 41, 80):
        counts = allocate_types(n)
        assert sum(counts.values()) == n
        assert set(counts) == set(GOLDEN_TYPES)
    assert allocate_types(80)["single-fact"] == 16
    with pytest.raises(ValueError):
        allocate_types(0)


async def test_draft_golden_builds_valid_items_of_every_type() -> None:
    papers = [
        sample_paper(f"2406.{i:05d}", f"Paper {i}", f"Abstract {i} about topic {i}.", ["cs.AI"])
        for i in range(1, 31)
    ]
    n = 7  # allocate_types(7): one of each type
    assert allocate_types(n) == dict.fromkeys(GOLDEN_TYPES, 1)

    def script() -> GenericFakeChatModel:
        return _json_model(
            *[{"question": "What does it do?", "key_points": ["it does things"]} for _ in range(5)],
            {"questions": ["Which JWST paper measured exoplanet atmospheres?"]},
            {"questions": ["What should I cook tonight?"]},
        )

    items = await draft_golden(script(), papers, n=n, seed=1, concurrency=1)
    assert [i.type for i in items] == list(GOLDEN_TYPES)
    assert [i.id for i in items] == [f"g{k:03d}" for k in range(1, 8)]
    lookup = next(i for i in items if i.type == "lookup")
    assert lookup.expected_filters is not None
    assert lookup.expected_filters.paper_id is not None
    assert lookup.expected_filters.paper_id in lookup.question
    filtered = next(i for i in items if i.type == "filtered")
    assert filtered.expected_filters is not None and filtered.expected_filters.categories == [
        "cs.AI"
    ]
    assert items[-1].expected_intent == "out_of_scope" and items[-1].should_refuse
    again = await draft_golden(script(), papers, n=n, seed=1, concurrency=1)
    assert [i.expected_ids for i in again] == [i.expected_ids for i in items]  # seeded sampling


async def test_draft_golden_rejects_tiny_corpus() -> None:
    with pytest.raises(ValueError, match="need at least"):
        await draft_golden(_json_model(), [PAPER], n=40)


class FakeLangSmithClient:
    def __init__(self, existing: list[str], has: bool = True) -> None:
        self._has = has
        self.existing = existing
        self.created: list[dict[str, Any]] = []
        self.datasets: list[str] = []

    def has_dataset(self, *, dataset_name: str) -> bool:
        return self._has

    def create_dataset(self, dataset_name: str, **kw: Any) -> None:
        self.datasets.append(dataset_name)

    def list_examples(self, *, dataset_name: str) -> list[Any]:
        class Ex:
            def __init__(self, qid: str) -> None:
                self.metadata = {"question_id": qid}

        return [Ex(q) for q in self.existing]

    def create_examples(self, *, dataset_name: str, examples: list[dict[str, Any]]) -> None:
        self.created.extend(examples)


def test_sync_golden_dataset_only_adds_missing() -> None:
    items = parse_golden(
        [
            {
                "id": "q1",
                "question": "What is RAG?",
                "type": "topic",
                "expected_intent": "search",
                "expected_ids": ["2406.00001"],
                "key_points": ["k"],
            },
            {
                "id": "q2",
                "question": "Weather?",
                "type": "out-of-scope",
                "expected_intent": "out_of_scope",
            },
        ]
    )
    assert golden_examples(items)[0]["outputs"]["expected_ids"] == ["2406.00001"]
    client = FakeLangSmithClient(existing=["q1"], has=False)
    assert sync_golden_dataset(items, client=client) == 1
    assert client.datasets == ["research-radar-golden"]
    assert [e["metadata"]["question_id"] for e in client.created] == ["q2"]
    assert (
        recall_evaluator({"retrieved_ids": ["2406.00001"]}, {"expected_ids": ["2406.00001"]})[
            "score"
        ]
        == 1.0
    )
    assert recall_evaluator({"retrieved_ids": []}, {"expected_ids": []})["score"] is None
