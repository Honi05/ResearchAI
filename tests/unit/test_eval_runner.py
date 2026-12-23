from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from radar.evals.golden import GoldenItem, parse_golden
from radar.evals.judge import JudgeVerdict
from radar.evals.runner import (
    build_full_report,
    build_retrieval_report,
    evaluate_retrieval,
    full_eval_results,
    item_scores,
    plan_queries,
    retrieval_eval_results,
    retrieval_systems,
    run_full_eval,
    summarize_ops,
)
from radar.kb.store import KnowledgeBase
from radar.llm.structured import StructuredOutputError
from radar.models import NodeTiming, Paper, RunRecord
from radar.testing.fakes import sample_paper

PAPERS = [
    sample_paper(
        "2406.00001",
        "Retrieval augmented generation survey",
        "We survey retrieval augmented generation.",
    ),
    sample_paper(
        "2406.00002", "Speculative decoding with tree drafts", "Tree drafts make decoding faster."
    ),
    sample_paper(
        "2406.00003", "Code generation with retrieval", "Retrieval helps code generation models."
    ),
]
PAPER_MAP = {p.id: p for p in PAPERS}

GOLDEN = parse_golden(
    [
        {
            "id": "q1",
            "question": "Which survey covers retrieval augmented generation?",
            "type": "single-fact",
            "expected_intent": "search",
            "expected_ids": ["2406.00001"],
            "key_points": ["RAG survey"],
        },
        {
            "id": "q2",
            "question": "How can decoding be made faster?",
            "type": "topic",
            "expected_intent": "search",
            "expected_ids": ["2406.00002"],
            "key_points": ["tree drafts"],
        },
        {
            "id": "q3",
            "question": "What does 2406.00003 propose?",
            "type": "lookup",
            "expected_intent": "lookup",
            "expected_ids": ["2406.00003"],
            "expected_filters": {"paper_id": "2406.00003"},
            "key_points": ["retrieval for code"],
        },
        {
            "id": "q4",
            "question": "What is the weather in Paris?",
            "type": "out-of-scope",
            "expected_intent": "out_of_scope",
        },
    ]
)


def _run(question: str, **kw: object) -> RunRecord:
    base: dict[str, object] = {
        "run_id": f"run-{abs(hash(question))}",
        "thread_id": "t",
        "variant": "graph",
        "question": question,
        "answer": "",
        "model": "fake:m",
        "created_at": datetime(2024, 6, 1, tzinfo=UTC),
        "total_ms": 100.0,
    }
    base.update(kw)
    return RunRecord.model_validate(base)


class ScriptedRuntime:
    def __init__(self, runs: dict[str, RunRecord | Exception]) -> None:
        self.runs = runs
        self.thread_ids: list[str | None] = []

    async def ask(self, question: str, thread_id: str | None = None) -> RunRecord:
        self.thread_ids.append(thread_id)
        result = self.runs[question]
        if isinstance(result, Exception):
            raise result
        return result


class FakeJudge:
    def __init__(self, verdict: JudgeVerdict | Exception) -> None:
        self.verdict = verdict
        self.calls: list[dict[str, object]] = []

    async def judge(
        self, *, question: str, key_points: list[str], answer: str, cited: list[Paper]
    ) -> JudgeVerdict:
        self.calls.append({"question": question, "cited": [p.id for p in cited]})
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict


def test_evaluate_retrieval_with_scripted_systems() -> None:
    systems = {
        "perfect": lambda item: list(item.expected_ids),
        "second": lambda item: ["zzzz.00000", *item.expected_ids],
    }
    outcome = evaluate_retrieval(GOLDEN, systems)
    assert {r.question_id for r in outcome.items} == {"q1", "q2"}  # only retrieval items
    assert outcome.systems["perfect"] == {"recall@5": 1.0, "mrr": 1.0, "ndcg@5": 1.0}
    assert outcome.systems["second"]["mrr"] == pytest.approx(0.5)
    assert outcome.by_type["second"]["topic"]["recall@5"] == 1.0
    results = retrieval_eval_results("e1", outcome)
    assert len(results) == 2 * 2 * 3
    assert {r.run_id for r in results} == {"retrieval:perfect", "retrieval:second"}


def test_evaluate_retrieval_requires_retrieval_items() -> None:
    with pytest.raises(ValueError, match="no retrieval items"):
        evaluate_retrieval([GOLDEN[3]], {"x": lambda item: []})


def test_default_systems_against_kb(tmp_path: Path) -> None:
    with KnowledgeBase(tmp_path / "eval.db") as kb:
        kb.upsert_papers(PAPERS)
        with retrieval_systems(kb, PAPERS, planned={"q1": "retrieval survey"}) as systems:
            assert set(systems) == {"bm25", "fts5", "bm25+plan_query"}
            outcome = evaluate_retrieval(GOLDEN, systems)  # q2 falls back to its question
        report = build_retrieval_report(
            outcome, eval_id="e1", corpus_size=3, golden_size=len(GOLDEN)
        )
    assert report.kind == "retrieval"
    assert report.metrics == outcome.systems["bm25"]
    # both questions share obvious keywords with their paper: every system must find them
    # (a zero here for fts5 means the MATCH expression is being mangled)
    for system in systems:
        assert report.retrieval[system]["recall@5"] == 1.0, system


def test_fts5_system_survives_query_syntax_in_questions(tmp_path: Path) -> None:
    tricky = GoldenItem.model_validate(
        {
            "id": "t1",
            "question": 'What about "tree drafts": AND NEAR(decoding) - faster? *',
            "type": "single-fact",
            "expected_intent": "search",
            "expected_ids": ["2406.00002"],
            "key_points": ["tree drafts"],
        }
    )
    with KnowledgeBase(tmp_path / "eval.db") as kb:
        kb.upsert_papers(PAPERS)
        with retrieval_systems(kb, PAPERS) as systems:
            assert "2406.00002" in systems["fts5"](tricky)
            assert "2406.00002" in systems["bm25"](tricky)


async def test_plan_queries_only_rewrites_retrieval_items() -> None:
    seen: list[str] = []

    async def planner(question: str) -> str:
        seen.append(question)
        return question.upper()

    planned = await plan_queries(GOLDEN, planner)
    assert set(planned) == {"q1", "q2"}
    assert planned["q2"] == "HOW CAN DECODING BE MADE FASTER?"


def test_item_scores_for_answer_with_flagged_citation() -> None:
    run = _run(
        GOLDEN[0].question,
        intent="search",
        answer="A survey [2406.00001].",
        retrieved_ids=["2406.00003", "2406.00001"],
        citations=["2406.00001"],
        flagged_citations=["9999.99999"],
    )
    scores = item_scores(GOLDEN[0], run, PAPER_MAP)
    assert scores["recall@5"] == 1.0
    assert scores["mrr"] == pytest.approx(0.5)
    assert scores["routing_accuracy"] == 1.0
    assert scores["refusal_correctness"] == 1.0
    assert scores["citation_validity"] == pytest.approx(0.5)
    assert scores["error"] == 0.0


def test_item_scores_react_has_no_routing_and_lookup_has_no_retrieval() -> None:
    run = _run(
        GOLDEN[2].question,
        variant="react",
        intent=None,
        answer="It proposes X [2406.00003].",
        retrieved_ids=["2406.00003"],
        citations=["2406.00003"],
    )
    scores = item_scores(GOLDEN[2], run, PAPER_MAP)
    assert "routing_accuracy" not in scores
    assert "recall@5" not in scores
    assert scores["citation_validity"] == 1.0


def test_item_scores_refusal_item() -> None:
    refused = _run(GOLDEN[3].question, intent="out_of_scope", answer="That is out of scope.")
    answered = _run(GOLDEN[3].question, intent="search", answer="Sunny, 25 degrees.")
    assert item_scores(GOLDEN[3], refused, PAPER_MAP)["refusal_correctness"] == 1.0
    scores = item_scores(GOLDEN[3], answered, PAPER_MAP)
    assert scores["refusal_correctness"] == 0.0 and scores["routing_accuracy"] == 0.0
    assert "citation_validity" not in scores


async def test_run_full_eval_scores_judges_and_survives_failures() -> None:
    runtime = ScriptedRuntime(
        {
            GOLDEN[0].question: _run(
                GOLDEN[0].question,
                intent="search",
                answer="Survey [2406.00001].",
                retrieved_ids=["2406.00001"],
                citations=["2406.00001"],
            ),
            GOLDEN[1].question: RuntimeError("mcp died"),
            GOLDEN[2].question: _run(
                GOLDEN[2].question,
                intent="lookup",
                answer="Code RAG [2406.00003].",
                retrieved_ids=["2406.00003"],
                citations=["2406.00003"],
            ),
            GOLDEN[3].question: _run(
                GOLDEN[3].question, intent="out_of_scope", answer="Out of scope."
            ),
        }
    )
    judge = FakeJudge(JudgeVerdict(correctness=0.75, faithfulness=1.0, rationale="ok"))
    seen: list[str] = []
    outcomes = await run_full_eval(
        GOLDEN,
        runtime,
        papers=PAPER_MAP,
        judge=judge,
        variant="graph",
        model_name="fake:m",
        eval_id="e1",
        on_item=lambda o: seen.append(o.question_id),
    )
    assert seen == ["q1", "q2", "q3", "q4"]
    assert runtime.thread_ids == ["eval-e1-q1", "eval-e1-q2", "eval-e1-q3", "eval-e1-q4"]
    by_id = {o.question_id: o for o in outcomes}
    assert by_id["q1"].scores["correctness"] == 0.75 and by_id["q1"].judge_rationale == "ok"
    assert by_id["q2"].run.error == "RuntimeError: mcp died"
    assert by_id["q2"].run.thread_id == "eval-e1-q2"
    assert by_id["q2"].scores["error"] == 1.0 and "correctness" not in by_id["q2"].scores
    assert "correctness" not in by_id["q4"].scores  # refusal items are not judged
    assert [c["cited"] for c in judge.calls] == [["2406.00001"], ["2406.00003"]]

    report = build_full_report(
        outcomes,
        eval_id="e1",
        variant="graph",
        model_name="fake:m",
        judge_model="fake:judge",
        corpus_size=3,
    )
    assert report.metrics["correctness"] == 0.75
    assert report.metrics["error"] == pytest.approx(0.25)
    assert report.rubric is not None and "faithfulness" in report.rubric
    assert report.by_type["out-of-scope"]["refusal_correctness"] == 1.0
    results = full_eval_results("e1", outcomes)
    assert {r.question_id for r in results} == {"q1", "q2", "q3", "q4"}


async def test_judge_failure_is_recorded_not_raised() -> None:
    item = GOLDEN[0]
    runtime = ScriptedRuntime(
        {
            item.question: _run(
                item.question,
                intent="search",
                answer="x [2406.00001]",
                retrieved_ids=["2406.00001"],
                citations=["2406.00001"],
            )
        }
    )
    outcomes = await run_full_eval(
        [item],
        runtime,
        papers=PAPER_MAP,
        judge=FakeJudge(StructuredOutputError("bad json")),
        variant="graph",
        model_name="fake:m",
        eval_id="e2",
    )
    assert outcomes[0].scores["judge_error"] == 1.0
    assert "correctness" not in outcomes[0].scores


def test_summarize_ops_percentiles_nodes_and_retries() -> None:
    t = datetime(2024, 6, 1, tzinfo=UTC)
    runs = [
        _run(
            "a",
            total_ms=100.0,
            llm_ms=60.0,
            tool_ms=10.0,
            tokens_in=10,
            tokens_out=5,
            node_timings=[NodeTiming(node="retrieve", started_at=t, duration_ms=10.0)],
        ),
        _run(
            "b",
            total_ms=300.0,
            llm_ms=200.0,
            tool_ms=30.0,
            tokens_in=20,
            tokens_out=5,
            error="boom",
            node_timings=[
                NodeTiming(node="retrieve", started_at=t, duration_ms=20.0),
                NodeTiming(node="rewrite", started_at=t, duration_ms=5.0),
                NodeTiming(node="retrieve", started_at=t, duration_ms=10.0),
            ],
        ),
    ]
    ops = summarize_ops(runs)
    assert ops.p50_ms == pytest.approx(200.0)
    assert ops.p95_ms == pytest.approx(290.0)
    assert ops.mean_llm_ms == pytest.approx(130.0) and ops.mean_tool_ms == pytest.approx(20.0)
    assert ops.nodes["retrieve"].count == 3
    assert ops.nodes["retrieve"].mean_ms == pytest.approx(40 / 3)
    assert ops.tokens_in == 30 and ops.tokens_out == 10
    assert ops.retry_rate == 0.5 and ops.error_rate == 0.5
    with pytest.raises(ValueError):
        summarize_ops([])


def test_golden_item_type_reexport() -> None:
    assert isinstance(GOLDEN[0], GoldenItem)
