from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from radar.evals.golden import (
    GoldenError,
    GoldenItem,
    coverage_problems,
    dump_golden,
    load_golden,
    parse_golden,
    validate_against_corpus,
)

VALID_YAML = """
- id: g001
  question: Which paper proposes speculative decoding with tree drafts?
  type: single-fact
  expected_intent: search
  expected_ids: ["2406.00002"]
  key_points: ["tree-structured drafts", "faster decoding"]
- id: g002
  question: What does arXiv 2406.00001 propose?
  type: lookup
  expected_intent: lookup
  expected_ids: ["2406.00001"]
  expected_filters: {paper_id: "2406.00001"}
  key_points: ["a survey of RAG"]
- id: g003
  question: Recent cs.CL papers on retrieval augmented generation since 2024-06-05?
  type: filtered
  expected_intent: search
  expected_ids: ["2406.00001"]
  expected_filters: {categories: ["cs.CL"], since: "2024-06-05"}
  key_points: ["RAG survey"]
- id: g004
  question: What is the boiling point of water on Mars?
  type: out-of-scope
  expected_intent: out_of_scope
- id: g005
  question: Which 2024 paper measured exoplanet atmospheres with JWST?
  type: unanswerable
  expected_intent: search
"""


def _item(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "x1",
        "question": "What is RAG?",
        "type": "topic",
        "expected_intent": "search",
        "expected_ids": ["2406.00001"],
        "key_points": ["retrieval + generation"],
    }
    base.update(overrides)
    return base


def test_load_valid_golden(tmp_path: Path) -> None:
    path = tmp_path / "golden.yaml"
    path.write_text(VALID_YAML, encoding="utf-8")
    items = load_golden(path)
    assert [i.id for i in items] == ["g001", "g002", "g003", "g004", "g005"]
    assert items[3].should_refuse is True and items[4].should_refuse is True
    assert items[0].should_refuse is False
    assert items[2].expected_filters is not None
    assert str(items[2].expected_filters.since) == "2024-06-05"
    assert [i.is_retrieval_item for i in items] == [True, False, True, False, False]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"expected_ids": []}, "at least one expected_id"),
        ({"key_points": []}, "need key_points"),
        (
            {"type": "out-of-scope", "expected_ids": [], "key_points": []},
            "expected_intent out_of_scope",
        ),
        ({"type": "unanswerable", "expected_ids": ["2406.00001"]}, "no expected_ids"),
        (
            {"type": "unanswerable", "expected_ids": [], "should_refuse": False},
            "should_refuse must be True",
        ),
        ({"type": "filtered"}, "expected_filters"),
        ({"type": "lookup", "expected_intent": "lookup"}, "paper_id"),
        ({"type": "made-up"}, "Input should be"),
        ({"expected_intent": "stats"}, "expected_intent search"),
        ({"expected_ids": ["2406.00001v2"]}, "versionless arXiv ids: 2406.00001v2"),
    ],
)
def test_invalid_items_are_rejected_with_reason(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(GoldenError, match=message):
        parse_golden([_item(**overrides)])


def test_duplicate_ids_and_non_list_rejected() -> None:
    with pytest.raises(GoldenError, match="duplicate ids: x1"):
        parse_golden([_item(), _item()])
    with pytest.raises(GoldenError, match="YAML list"):
        parse_golden({"id": "x1"})


def test_errors_are_aggregated_per_item() -> None:
    with pytest.raises(GoldenError) as info:
        parse_golden([_item(id="a", expected_ids=[]), _item(id="b", key_points=[])])
    assert "a:" in str(info.value) and "b:" in str(info.value)


def test_dump_round_trips(tmp_path: Path) -> None:
    items = parse_golden(
        [
            _item(),
            _item(
                id="x2",
                type="out-of-scope",
                expected_intent="out_of_scope",
                expected_ids=[],
                key_points=[],
            ),
        ]
    )
    path = tmp_path / "out" / "golden.draft.yaml"
    dump_golden(items, path, header="# DRAFT\n")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# DRAFT\n")
    assert "should_refuse: true" in text and "should_refuse: false" in text
    assert load_golden(path) == items


def test_validate_against_corpus_reports_missing_ids() -> None:
    items = [GoldenItem.model_validate(_item(expected_ids=["2406.00001", "2406.99999"]))]
    assert validate_against_corpus(items, {"2406.00001"}) == [
        "x1: expected_ids not in corpus: 2406.99999"
    ]
    assert validate_against_corpus(items, {"2406.00001", "2406.99999"}) == []


def test_coverage_problems_lists_thin_types() -> None:
    items = [GoldenItem.model_validate(_item(id=f"t{i}")) for i in range(3)]
    problems = coverage_problems(items, min_per_type=3)
    assert len(problems) == 6
    assert not any("'topic'" in p for p in problems)
