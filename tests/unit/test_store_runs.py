import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from radar.kb.store import KnowledgeBase
from radar.models import EvalResult, NodeTiming, RunRecord

T0 = datetime(2024, 6, 1, 12, 0, tzinfo=UTC)


def _run(run_id: str, minutes: int = 0, **overrides: object) -> RunRecord:
    created = T0 + timedelta(minutes=minutes)
    data: dict[str, object] = {
        "run_id": run_id,
        "thread_id": "thread-1",
        "variant": "graph",
        "question": "What is new in RAG?",
        "answer": "Hybrid retrieval helps [2404.10002].",
        "retrieved_ids": ["2404.10002", "2404.10001"],
        "citations": ["2404.10002"],
        "flagged_citations": ["9999.00000"],
        "intent": "search",
        "model": "fake:model",
        "created_at": created,
        "total_ms": 123.4,
        "llm_ms": 100.0,
        "tool_ms": 20.0,
        "tokens_in": 500,
        "tokens_out": 80,
        "node_timings": [
            NodeTiming(node="route", started_at=created, duration_ms=10.0),
            NodeTiming(
                node="retrieve", started_at=created + timedelta(seconds=1), duration_ms=20.0
            ),
        ],
    }
    data.update(overrides)
    return RunRecord.model_validate(data)


def test_record_and_get_roundtrip(tmp_kb: KnowledgeBase) -> None:
    run = _run("r1")
    tmp_kb.record_run(run)
    assert tmp_kb.get_run("r1") == run


def test_get_missing_run(tmp_kb: KnowledgeBase) -> None:
    assert tmp_kb.get_run("nope") is None


def test_optional_fields_roundtrip(tmp_kb: KnowledgeBase) -> None:
    run = _run("r2", intent=None, error="LLM parse failure", node_timings=[], variant="react")
    tmp_kb.record_run(run)
    assert tmp_kb.get_run("r2") == run


def test_list_runs_newest_first_with_limit(tmp_kb: KnowledgeBase) -> None:
    for i in range(5):
        tmp_kb.record_run(_run(f"r{i}", minutes=i))
    runs = tmp_kb.list_runs(limit=3)
    assert [r.run_id for r in runs] == ["r4", "r3", "r2"]
    assert all(len(r.node_timings) == 2 for r in runs)
    assert [t.node for t in runs[0].node_timings] == ["route", "retrieve"]


def test_list_runs_empty_and_nonpositive_limit(tmp_kb: KnowledgeBase) -> None:
    assert tmp_kb.list_runs() == []
    tmp_kb.record_run(_run("r1"))
    assert tmp_kb.list_runs(limit=0) == []


def test_record_run_twice_replaces_instead_of_duplicating(tmp_kb: KnowledgeBase) -> None:
    tmp_kb.record_run(_run("r1"))
    tmp_kb.record_run(_run("r1", answer="updated", node_timings=[]))
    runs = tmp_kb.list_runs()
    assert len(runs) == 1
    assert runs[0].answer == "updated"
    assert runs[0].node_timings == []


def test_record_eval_results(tmp_path: Path) -> None:
    db = tmp_path / "radar.db"
    with KnowledgeBase(db) as kb:
        kb.record_eval_results([])
        kb.record_eval_results(
            [
                EvalResult(
                    eval_id="e1", run_id="r1", question_id="q1", metric="recall@5", score=1.0
                ),
                EvalResult(eval_id="e1", run_id="r1", question_id="q1", metric="mrr", score=0.5),
            ]
        )
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute(
            "SELECT eval_id, run_id, question_id, metric, score FROM eval_results ORDER BY metric"
        ).fetchall()
    assert rows == [("e1", "r1", "q1", "mrr", 0.5), ("e1", "r1", "q1", "recall@5", 1.0)]
