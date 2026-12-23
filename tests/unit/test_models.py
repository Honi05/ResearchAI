from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from radar.models import Filters, KBStats, NodeTiming, Paper, RunRecord, UpsertResult


def test_paper_defaults_and_json_roundtrip() -> None:
    p = Paper(
        id="2401.01234",
        title="T",
        abstract="A",
        published=datetime(2024, 1, 2, tzinfo=UTC),
        updated=datetime(2024, 1, 3, tzinfo=UTC),
    )
    assert p.authors == [] and p.categories == []
    assert p.pdf_url is None and p.ingested_at is None
    assert Paper.model_validate_json(p.model_dump_json()) == p


def test_run_record_rejects_unknown_variant() -> None:
    with pytest.raises(ValidationError):
        RunRecord.model_validate(
            {
                "run_id": "r",
                "thread_id": "t",
                "variant": "bogus",
                "question": "q",
                "answer": "a",
                "model": "m",
                "created_at": datetime(2024, 1, 1, tzinfo=UTC),
                "total_ms": 1.0,
            }
        )


def test_run_record_defaults_and_nested_timings() -> None:
    r = RunRecord(
        run_id="r",
        thread_id="t",
        variant="graph",
        question="q",
        answer="a",
        model="m",
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
        total_ms=12.5,
        node_timings=[
            NodeTiming(node="route", started_at=datetime(2024, 1, 1, tzinfo=UTC), duration_ms=3.0)
        ],
    )
    assert r.llm_ms == 0.0 and r.tokens_in == 0 and r.error is None and r.intent is None
    dumped = r.model_dump(mode="json")
    assert dumped["node_timings"][0]["node"] == "route"
    assert RunRecord.model_validate(dumped) == r


def test_small_models() -> None:
    assert UpsertResult() == UpsertResult(inserted=0, updated=0)
    assert Filters(since=date(2024, 5, 1)).categories is None
    s = KBStats(
        doc_count=0,
        avg_doc_len=0.0,
        categories={},
        earliest_published=None,
        latest_published=None,
        last_ingest=None,
    )
    assert s.doc_count == 0
