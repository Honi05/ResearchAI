"""Eval runners: deterministic retrieval-only eval and full end-to-end eval."""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Protocol

from pydantic import BaseModel, Field

from radar.evals.golden import GoldenItem, GoldenType
from radar.evals.judge import JUDGE_RUBRIC, Judge
from radar.evals.metrics import (
    CITATION_VALIDITY,
    CORRECTNESS,
    ERROR,
    FAITHFULNESS,
    JUDGE_ERROR,
    MRR,
    NDCG_AT_5,
    RECALL_AT_5,
    REFUSAL,
    ROUTING,
    citation_validity,
    is_refusal,
    mean,
    mrr,
    ndcg_at_k,
    percentile,
    recall_at_k,
    refusal_correctness,
)
from radar.evals.report import CostRow, EvalReport, NodeStats, OpsSummary
from radar.kb.fts_baseline import FTS5Baseline
from radar.kb.store import KnowledgeBase
from radar.llm.structured import StructuredOutputError
from radar.models import EvalResult, Paper, RunRecord, Variant

log = logging.getLogger(__name__)

RETRIEVAL_DEPTH = 10
SearchFn = Callable[[GoldenItem], list[str]]
QueryPlanner = Callable[[str], Awaitable[str]]


def new_eval_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:6]


# --------------------------------------------------------------------------- retrieval-only


@contextmanager
def retrieval_systems(
    kb: KnowledgeBase,
    papers: Iterable[Paper],
    *,
    planned: Mapping[str, str] | None = None,
) -> Iterator[dict[str, SearchFn]]:
    """Yield the retrieval systems; owns (and closes) the in-memory FTS5 baseline."""
    fts = FTS5Baseline(papers)
    try:
        yield _build_systems(kb, fts, planned)
    finally:
        fts.close()


def _build_systems(
    kb: KnowledgeBase, fts: FTS5Baseline, planned: Mapping[str, str] | None
) -> dict[str, SearchFn]:
    def bm25(item: GoldenItem) -> list[str]:
        return [h.id for h in kb.search(item.question, k=RETRIEVAL_DEPTH)]

    def fts5(item: GoldenItem) -> list[str]:
        # FTS5Baseline sanitizes the question itself (bare words, quoted, OR-ed)
        return fts.search(item.question, k=RETRIEVAL_DEPTH)

    systems: dict[str, SearchFn] = {"bm25": bm25, "fts5": fts5}
    if planned is not None:
        plan = dict(planned)

        def bm25_planned(item: GoldenItem) -> list[str]:
            return [h.id for h in kb.search(plan.get(item.id, item.question), k=RETRIEVAL_DEPTH)]

        systems["bm25+plan_query"] = bm25_planned
    return systems


class RetrievalItemResult(BaseModel):
    question_id: str
    type: GoldenType
    system: str
    retrieved: list[str]
    scores: dict[str, float]


class RetrievalOutcome(BaseModel):
    systems: dict[str, dict[str, float]]
    by_type: dict[str, dict[str, dict[str, float]]]  # system -> type -> metric -> value
    items: list[RetrievalItemResult]


def retrieval_scores(
    retrieved: Sequence[str], expected: Sequence[str], k: int = 5
) -> dict[str, float]:
    return {
        RECALL_AT_5: recall_at_k(retrieved, expected, k),
        MRR: mrr(retrieved, expected),
        NDCG_AT_5: ndcg_at_k(retrieved, expected, k),
    }


def _mean_scores(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for metric, value in row.items():
            buckets[metric].append(value)
    return {m: v for m, vals in buckets.items() if (v := mean(vals)) is not None}


def evaluate_retrieval(
    items: Sequence[GoldenItem], systems: Mapping[str, SearchFn], *, k: int = 5
) -> RetrievalOutcome:
    targets = [i for i in items if i.is_retrieval_item]
    if not targets:
        raise ValueError("golden set has no retrieval items")
    results: list[RetrievalItemResult] = []
    for name, search in systems.items():
        for item in targets:
            retrieved = search(item)
            results.append(
                RetrievalItemResult(
                    question_id=item.id,
                    type=item.type,
                    system=name,
                    retrieved=retrieved,
                    scores=retrieval_scores(retrieved, item.expected_ids, k),
                )
            )
    summary = {
        name: _mean_scores(r.scores for r in results if r.system == name) for name in systems
    }
    by_type: dict[str, dict[str, dict[str, float]]] = {}
    for name in systems:
        types = dict.fromkeys(r.type for r in results if r.system == name)
        by_type[name] = {
            t: _mean_scores(r.scores for r in results if r.system == name and r.type == t)
            for t in types
        }
    return RetrievalOutcome(systems=summary, by_type=by_type, items=results)


def build_retrieval_report(
    outcome: RetrievalOutcome,
    *,
    eval_id: str,
    corpus_size: int,
    golden_size: int,
    primary: str = "bm25",
    planner_model: str | None = None,
) -> EvalReport:
    return EvalReport(
        eval_id=eval_id,
        created_at=datetime.now(UTC),
        kind="retrieval",
        model=planner_model,
        corpus_size=corpus_size,
        golden_size=golden_size,
        metrics=outcome.systems[primary],
        by_type=outcome.by_type[primary],
        retrieval=outcome.systems,
        items=[r.model_dump() for r in outcome.items],
    )


def retrieval_eval_results(eval_id: str, outcome: RetrievalOutcome) -> list[EvalResult]:
    return [
        EvalResult(
            eval_id=eval_id,
            run_id=f"retrieval:{r.system}",
            question_id=r.question_id,
            metric=metric,
            score=score,
        )
        for r in outcome.items
        for metric, score in r.scores.items()
    ]


async def plan_queries(items: Sequence[GoldenItem], planner: QueryPlanner) -> dict[str, str]:
    """Rewrite each retrieval question with the graph's plan_query step (LLM, not in CI)."""
    planned: dict[str, str] = {}
    for item in items:
        if item.is_retrieval_item:
            planned[item.id] = await planner(item.question)
    return planned


# --------------------------------------------------------------------------- full eval


class AskRuntime(Protocol):
    async def ask(self, question: str, thread_id: str | None = None) -> RunRecord: ...


class ItemOutcome(BaseModel):
    question_id: str
    type: GoldenType
    run: RunRecord
    scores: dict[str, float] = Field(default_factory=dict)
    judge_rationale: str | None = None


def item_scores(
    item: GoldenItem, run: RunRecord, papers: Mapping[str, Paper], *, k: int = 5
) -> dict[str, float]:
    scores: dict[str, float] = {ERROR: 1.0 if run.error else 0.0}
    if item.expected_ids and item.type != "lookup":
        scores.update(retrieval_scores(run.retrieved_ids, item.expected_ids, k))
    if run.intent is not None:  # the ReAct baseline has no router
        scores[ROUTING] = 1.0 if run.intent == item.expected_intent else 0.0
    scores[REFUSAL] = refusal_correctness(item.should_refuse, is_refusal(run))
    allowed = {c for c in run.citations if c in papers and c in run.retrieved_ids}
    validity = citation_validity([*run.citations, *run.flagged_citations], allowed)
    if validity is not None:
        scores[CITATION_VALIDITY] = validity
    return scores


def _failed_run(
    item: GoldenItem, *, thread_id: str, variant: Variant, model_name: str, exc: Exception
) -> RunRecord:
    return RunRecord(
        run_id=f"failed-{uuid.uuid4().hex}",
        thread_id=thread_id,
        variant=variant,
        question=item.question,
        answer="",
        model=model_name,
        created_at=datetime.now(UTC),
        total_ms=0.0,
        error=f"{type(exc).__name__}: {exc}",
    )


async def run_full_eval(
    items: Sequence[GoldenItem],
    runtime: AskRuntime,
    *,
    papers: Mapping[str, Paper],
    judge: Judge | None,
    variant: Variant,
    model_name: str,
    eval_id: str,
    k: int = 5,
    on_item: Callable[[ItemOutcome], None] | None = None,
) -> list[ItemOutcome]:
    outcomes: list[ItemOutcome] = []
    for item in items:
        thread_id = f"eval-{eval_id}-{item.id}"
        try:
            run = await runtime.ask(item.question, thread_id=thread_id)
        except Exception as exc:  # one bad item must not abort the eval
            log.exception("eval item %s failed", item.id)
            run = _failed_run(
                item, thread_id=thread_id, variant=variant, model_name=model_name, exc=exc
            )
        scores = item_scores(item, run, papers, k=k)
        rationale: str | None = None
        if judge is not None and not item.should_refuse and item.key_points and not run.error:
            cited = [papers[c] for c in run.citations if c in papers]
            try:
                verdict = await judge.judge(
                    question=item.question,
                    key_points=item.key_points,
                    answer=run.answer,
                    cited=cited,
                )
            except StructuredOutputError as exc:
                log.warning("judge failed on %s: %s", item.id, exc)
                scores[JUDGE_ERROR] = 1.0
            else:
                scores[CORRECTNESS] = verdict.correctness
                scores[FAITHFULNESS] = verdict.faithfulness
                rationale = verdict.rationale
        outcome = ItemOutcome(
            question_id=item.id, type=item.type, run=run, scores=scores, judge_rationale=rationale
        )
        outcomes.append(outcome)
        if on_item is not None:
            on_item(outcome)
    return outcomes


def _retried(run: RunRecord) -> bool:
    # NOTE: not comparable across variants - graph = a `rewrite` node ran; react = more than
    # one `tools` step (the agent called tools repeatedly, not necessarily a retry).
    nodes = [t.node for t in run.node_timings]
    return "rewrite" in nodes or nodes.count("tools") > 1


def summarize_ops(runs: Sequence[RunRecord]) -> OpsSummary:
    if not runs:
        raise ValueError("no runs to summarize")
    totals = [r.total_ms for r in runs]
    per_node: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        for timing in run.node_timings:
            per_node[timing.node].append(timing.duration_ms)
    return OpsSummary(
        n_runs=len(runs),
        p50_ms=percentile(totals, 50),
        p95_ms=percentile(totals, 95),
        mean_llm_ms=sum(r.llm_ms for r in runs) / len(runs),
        mean_tool_ms=sum(r.tool_ms for r in runs) / len(runs),
        nodes={
            node: NodeStats(count=len(v), mean_ms=sum(v) / len(v), p95_ms=percentile(v, 95))
            for node, v in per_node.items()
        },
        tokens_in=sum(r.tokens_in for r in runs),
        tokens_out=sum(r.tokens_out for r in runs),
        retry_rate=sum(1 for r in runs if _retried(r)) / len(runs),
        error_rate=sum(1 for r in runs if r.error) / len(runs),
    )


def aggregate(
    outcomes: Sequence[ItemOutcome],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    overall = _mean_scores(o.scores for o in outcomes)
    types = dict.fromkeys(o.type for o in outcomes)
    by_type: dict[str, dict[str, float]] = {
        t: _mean_scores(o.scores for o in outcomes if o.type == t) for t in types
    }
    return overall, by_type


def build_full_report(
    outcomes: Sequence[ItemOutcome],
    *,
    eval_id: str,
    variant: Variant,
    model_name: str,
    judge_model: str | None,
    corpus_size: int,
    costs: Sequence[CostRow] = (),
) -> EvalReport:
    overall, by_type = aggregate(outcomes)
    items: list[dict[str, Any]] = [
        {
            "question_id": o.question_id,
            "type": o.type,
            "run_id": o.run.run_id,
            "answer": o.run.answer,
            "retrieved_ids": o.run.retrieved_ids,
            "citations": o.run.citations,
            "flagged_citations": o.run.flagged_citations,
            "total_ms": o.run.total_ms,
            "error": o.run.error,
            "scores": o.scores,
            "judge_rationale": o.judge_rationale,
        }
        for o in outcomes
    ]
    return EvalReport(
        eval_id=eval_id,
        created_at=datetime.now(UTC),
        kind="full",
        variant=variant,
        model=model_name,
        judge_model=judge_model,
        corpus_size=corpus_size,
        golden_size=len(outcomes),
        metrics=overall,
        by_type=by_type,
        ops=summarize_ops([o.run for o in outcomes]),
        costs=list(costs),
        rubric=JUDGE_RUBRIC if judge_model else None,
        items=items,
    )


def full_eval_results(eval_id: str, outcomes: Sequence[ItemOutcome]) -> list[EvalResult]:
    return [
        EvalResult(
            eval_id=eval_id, run_id=o.run.run_id, question_id=o.question_id, metric=m, score=s
        )
        for o in outcomes
        for m, s in o.scores.items()
    ]
