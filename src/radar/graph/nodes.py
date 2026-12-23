"""Graph nodes. Dependencies are bound by closure in :func:`make_nodes` (see build.py).

Per-run mutable data (LLM time, tokens, errors, the final RunRecord) lives in the
:class:`~radar.tracing.timing.RunMetrics` found at ``config["configurable"]["radar_metrics"]``;
everything else a node needs comes from ``GraphDeps`` (shared, read-only).
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs
from langgraph.constants import TAG_NOSTREAM

from radar.config import Settings
from radar.graph import prompts
from radar.graph.citations import check_citations, find_arxiv_ids, normalize_id, strip_citations
from radar.graph.recorder import RunRecorder
from radar.graph.schemas import (
    GeneratedAnswer,
    GradeResult,
    PlannedQuery,
    QueryPlan,
    RouteDecision,
)
from radar.graph.state import RadarState
from radar.kb.categories import is_valid_category
from radar.llm.structured import StructuredOutputError, astructured
from radar.mcp_client import RadarToolError, RadarTools
from radar.models import Filters, Hit, Intent, Paper, RunRecord, Variant
from radar.tracing.timing import AsyncNode, metrics_from_config, timed

logger = logging.getLogger(__name__)

MIN_RELEVANT = 2
"""``grade_docs`` -> ``generate`` once at least this many hits are relevant."""

NodeFn = AsyncNode[RadarState]


def _today() -> date:
    return datetime.now(UTC).date()


@dataclass(frozen=True)
class GraphDeps:
    model: BaseChatModel
    tools: RadarTools
    recorder: RunRecorder
    settings: Settings
    model_name: str
    variant: Variant = "graph"
    today: Callable[[], date] = field(default=_today)


def llm_config(config: RunnableConfig) -> RunnableConfig:
    """Config for internal LLM calls: tagged ``nostream`` so their raw (JSON) output is
    not emitted on the ``messages`` stream; only the final answer message is."""
    return merge_configs(config, {"tags": [TAG_NOSTREAM]})


_ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "last": -1,
}
_ORDINAL_RE = re.compile(
    r"\b(" + "|".join(_ORDINAL_WORDS) + r"|\d{1,2}(?:st|nd|rd|th))\b", re.IGNORECASE
)


def ordinal_index(text: str, count: int) -> int | None:
    """0-based index of the first ordinal in ``text`` ("the second paper" -> 1) among
    ``count`` items; ``None`` if ``text`` has no ordinal or it is out of range."""
    match = _ORDINAL_RE.search(text)
    if match is None:
        return None
    word = match.group(1).lower()
    number = _ORDINAL_WORDS.get(word)
    if number is None:
        number = int(word[:-2])
    index = count - 1 if number == -1 else number - 1
    return index if 0 <= index < count else None


_PAPER_NOUNS = r"(?:papers?|ones?|results?|stud(?:y|ies)|articles?)"
_PAPER_ORDINAL_RE = re.compile(
    _ORDINAL_RE.pattern
    + r"\s+(?:(?:cited|listed|retrieved|returned|mentioned)\s+)?"
    + _PAPER_NOUNS
    + r"\b",
    re.IGNORECASE,
)
"""An ordinal that refers to a paper ("the second paper", "the 3rd one"), not "last week"."""
_PAPER_REFERENCE_RE = re.compile(
    r"\b(?:(?:that|this|the)\s+(?:paper|study|article|one|result)|it|its)\b", re.IGNORECASE
)
"""A reference to "the" previously cited paper; used only when exactly one was cited."""


def _prior_citation(question: str, prior_citations: Sequence[str]) -> str | None:
    """The previous turn's citation a lookup question refers to, else ``None``.

    Only (a) an ordinal naming a paper ("the second paper") or (b) a reference word ("that
    paper", "its") when exactly one paper was cited count; anything else is not a guess."""
    match = _PAPER_ORDINAL_RE.search(question)
    if match is not None:
        index = ordinal_index(match.group(0), len(prior_citations))
        return prior_citations[index] if index is not None else None
    if len(prior_citations) == 1 and _PAPER_REFERENCE_RE.search(question):
        return prior_citations[0]
    return None


def sanitize_route(
    decision: RouteDecision, question: str, prior_citations: Sequence[str] = ()
) -> tuple[Intent, Filters]:
    """Drop invalid categories, normalise the paper id, demote id-less lookups to search.

    A lookup without an id falls back to an id in the question, then to one of the previous
    turn's citations (see :func:`_prior_citation`); otherwise it becomes a search."""
    categories = [c for c in (decision.categories or []) if is_valid_category(c)] or None
    paper_id = normalize_id(decision.paper_id) if decision.paper_id else None
    intent: Intent = decision.intent
    if intent == "lookup" and not paper_id:
        ids = find_arxiv_ids(question)
        paper_id = ids[0] if ids else None
    if intent == "lookup" and not paper_id and prior_citations:
        prior = _prior_citation(question, prior_citations)
        paper_id = normalize_id(prior) if prior is not None else None
    if intent == "lookup" and not paper_id:
        intent = "search"
    return intent, Filters(categories=categories, since=decision.since, paper_id=paper_id)


def route_after_route(state: RadarState) -> str:
    return state.get("intent", "search")


def make_route_after_grade(max_attempts: int) -> Callable[[RadarState], str]:
    def route_after_grade(state: RadarState) -> Literal["generate", "rewrite"]:
        if len(state.get("relevant_ids", [])) >= MIN_RELEVANT:
            return "generate"
        if state.get("attempts", 0) < max_attempts:
            return "rewrite"
        return "generate"

    return route_after_grade


def _hit_from_paper(paper: Paper) -> Hit:
    return Hit(
        id=paper.id,
        title=paper.title,
        snippet=paper.abstract[:300],
        score=1.0,
        published=paper.published,
    )


def _paper_from_hit(hit: Hit) -> Paper:
    return Paper(
        id=hit.id,
        title=hit.title,
        abstract=hit.snippet,
        published=hit.published,
        updated=hit.published,
    )


def make_nodes(deps: GraphDeps) -> dict[str, NodeFn]:
    """Build every node as a closure over ``deps``; keys are the graph node names."""

    def prior_messages(state: RadarState) -> list[AnyMessage]:
        return list(state.get("messages", []))

    def standalone(state: RadarState) -> str:
        """The question as made standalone by ``plan_query``, else the raw question."""
        return state.get("resolved_question") or state["question"]

    @timed("route")
    async def route(state: RadarState, config: RunnableConfig) -> dict[str, Any]:
        question = state["question"]
        messages = [
            SystemMessage(prompts.route_system(deps.today())),
            HumanMessage(prompts.with_history(question, prior_messages(state))),
        ]
        try:
            decision = await astructured(
                deps.model, RouteDecision, messages, config=llm_config(config)
            )
        except StructuredOutputError as exc:
            metrics_from_config(config).add_error("route", exc)
            return {"intent": "search", "filters": Filters()}
        prior = prompts.last_cited_ids(prior_messages(state))
        intent, filters = sanitize_route(decision, question, prior)
        return {"intent": intent, "filters": filters}

    @timed("plan_query")
    async def plan_query(state: RadarState, config: RunnableConfig) -> dict[str, Any]:
        question = state["question"]
        messages = [
            SystemMessage(prompts.PLAN_SYSTEM),
            HumanMessage(prompts.with_history(question, prior_messages(state))),
        ]
        try:
            planned = await astructured(deps.model, QueryPlan, messages, config=llm_config(config))
            query = planned.query.strip() or question
            resolved = (planned.resolved_question or "").strip()
        except StructuredOutputError as exc:
            metrics_from_config(config).add_error("plan_query", exc)
            query, resolved = question, ""
        return {"query": query, "attempts": 0, "resolved_question": resolved}

    @timed("retrieve")
    async def retrieve(state: RadarState, config: RunnableConfig) -> dict[str, Any]:
        filters = state.get("filters") or Filters()
        query = state.get("query") or state["question"]
        attempts = state.get("attempts", 0) + 1
        try:
            hits = await deps.tools.search_papers(
                query,
                k=deps.settings.top_k,
                categories=filters.categories,
                since=filters.since,
            )
        except RadarToolError as exc:  # tool error -> zero hits; dead server propagates
            logger.warning("search_papers failed: %s", exc)
            metrics_from_config(config).add_error("retrieve", exc)
            hits = []
        return {"hits": hits, "attempts": attempts, "relevant_ids": []}

    @timed("grade_docs")
    async def grade_docs(state: RadarState, config: RunnableConfig) -> dict[str, Any]:
        hits = state.get("hits", [])
        if not hits:
            return {"relevant_ids": []}
        messages = [
            SystemMessage(prompts.GRADE_SYSTEM),
            HumanMessage(
                f"Question: {standalone(state)}\n\nCandidates:\n{prompts.format_hits(hits)}"
            ),
        ]
        try:
            graded = await astructured(deps.model, GradeResult, messages, config=llm_config(config))
            wanted = {normalize_id(i) for i in graded.relevant_ids}
            relevant = [h.id for h in hits if h.id in wanted]
        except StructuredOutputError as exc:
            metrics_from_config(config).add_error("grade_docs", exc)
            relevant = [h.id for h in hits]  # fallback: treat all hits as relevant
        return {"relevant_ids": relevant}

    @timed("rewrite")
    async def rewrite(state: RadarState, config: RunnableConfig) -> dict[str, Any]:
        question = standalone(state)
        old = state.get("query") or question
        titles = "\n".join(f"- {h.title}" for h in state.get("hits", [])) or "(none)"
        messages = [
            SystemMessage(prompts.REWRITE_SYSTEM),
            HumanMessage(
                f"Question: {question}\nPrevious query: {old}\nTitles retrieved:\n{titles}"
            ),
        ]
        try:
            new = (
                await astructured(deps.model, PlannedQuery, messages, config=llm_config(config))
            ).query.strip()
        except StructuredOutputError as exc:
            metrics_from_config(config).add_error("rewrite", exc)
            new = ""
        if not new or new.lower() == old.lower():
            new = question if old != question else old
        return {"query": new}

    @timed("fetch_stats")
    async def fetch_stats(state: RadarState, config: RunnableConfig) -> dict[str, Any]:
        try:
            stats = await deps.tools.kb_stats()
        except RadarToolError as exc:
            logger.warning("kb_stats failed: %s", exc)
            metrics_from_config(config).add_error("fetch_stats", exc)
            stats = None
        return {"stats": stats}

    @timed("fetch_paper")
    async def fetch_paper(state: RadarState, config: RunnableConfig) -> dict[str, Any]:
        paper_id = (state.get("filters") or Filters()).paper_id or ""
        try:
            paper = await deps.tools.get_paper(paper_id)
        except RadarToolError as exc:
            logger.warning("get_paper(%s) failed: %s", paper_id, exc)
            metrics_from_config(config).add_error("fetch_paper", exc)
            paper = None
        if paper is None:
            return {"paper": None, "hits": [], "relevant_ids": []}
        return {"paper": paper, "hits": [_hit_from_paper(paper)], "relevant_ids": [paper.id]}

    async def load_paper(hit: Hit, config: RunnableConfig) -> Paper:
        try:
            paper = await deps.tools.get_paper(hit.id)
        except RadarToolError as exc:
            metrics_from_config(config).add_error("generate", f"get_paper({hit.id}): {exc}")
            paper = None
        return paper if paper is not None else _paper_from_hit(hit)

    async def load_papers(hits: list[Hit], config: RunnableConfig) -> list[Paper]:
        """Full abstracts for ``hits``, fetched concurrently (order preserved)."""
        return list(await asyncio.gather(*(load_paper(hit, config) for hit in hits)))

    @timed("generate")
    async def generate(state: RadarState, config: RunnableConfig) -> dict[str, Any]:
        question = standalone(state)
        intent = state.get("intent", "search")
        if intent == "stats":
            stats = state.get("stats")
            if stats is None:
                return {"answer": prompts.STATS_UNAVAILABLE_TEXT, "citations": []}
            system = prompts.STATS_SYSTEM
            context = f"Knowledge base statistics:\n{prompts.format_stats(stats)}"
        elif intent == "lookup":
            paper = state.get("paper")
            if paper is None:
                paper_id = (state.get("filters") or Filters()).paper_id or "?"
                return {
                    "answer": prompts.PAPER_NOT_FOUND_TEXT.format(paper_id=paper_id),
                    "citations": [],
                }
            system = prompts.GENERATE_SYSTEM
            context = f"Papers:\n{prompts.format_papers([paper])}"
        else:
            relevant = set(state.get("relevant_ids", []))
            hits = [h for h in state.get("hits", []) if h.id in relevant]
            if not hits:
                return {"answer": prompts.NO_EVIDENCE_TEXT, "citations": []}
            system = prompts.GENERATE_SYSTEM
            if len(hits) < MIN_RELEVANT:
                system = f"{system}\n\n{prompts.INSUFFICIENT_NOTE}"
            context = f"Papers:\n{prompts.format_papers(await load_papers(hits, config))}"
        messages = [
            SystemMessage(system),
            HumanMessage(f"{prompts.with_history(question, prior_messages(state))}\n\n{context}"),
        ]
        try:
            out = await astructured(
                deps.model, GeneratedAnswer, messages, config=llm_config(config)
            )
        except StructuredOutputError as exc:
            metrics_from_config(config).add_error("generate", exc)
            return {"answer": prompts.GENERATION_FAILED_TEXT.format(error=exc), "citations": []}
        return {"answer": out.answer.strip(), "citations": out.citations}

    @timed("check_citations")
    async def check_citations_node(state: RadarState, config: RunnableConfig) -> dict[str, Any]:
        answer = state.get("answer", "")
        cited = [*state.get("citations", []), *find_arxiv_ids(answer)]
        allowed = [h.id for h in state.get("hits", [])]
        kept, flagged = check_citations(cited, allowed)
        # Flagged ids must not stay visible as citations in the answer prose either.
        return {
            "answer": strip_citations(answer, flagged),
            "citations": kept,
            "flagged_citations": flagged,
        }

    @timed("refuse")
    async def refuse(state: RadarState, config: RunnableConfig) -> dict[str, Any]:
        return {"answer": prompts.REFUSAL_TEXT, "citations": [], "flagged_citations": []}

    @timed("record_run")
    async def record_run(state: RadarState, config: RunnableConfig) -> dict[str, Any]:
        metrics = metrics_from_config(config)
        configurable = config.get("configurable") or {}
        question = state["question"]
        answer = state.get("answer", "")
        run = RunRecord(
            run_id=state.get("run_id") or str(uuid4()),
            thread_id=str(configurable.get("thread_id", "")),
            variant=deps.variant,
            question=question,
            answer=answer,
            retrieved_ids=[h.id for h in state.get("hits", [])],
            citations=list(state.get("citations", [])),
            flagged_citations=list(state.get("flagged_citations", [])),
            intent=state.get("intent"),
            model=deps.model_name,
            created_at=metrics.started_at,
            total_ms=metrics.elapsed_ms(),
            llm_ms=metrics.llm_ms,
            tool_ms=max(0.0, deps.tools.tool_ms - metrics.tool_ms_start),
            tokens_in=metrics.tokens_in,
            tokens_out=metrics.tokens_out,
            error="; ".join(metrics.errors) or None,
            node_timings=list(state.get("timings", [])),
        )
        try:
            await asyncio.to_thread(deps.recorder.record, run)
        except Exception as exc:
            logger.exception("recording run %s failed", run.run_id)
            metrics.add_error("record_run", exc)
            run = run.model_copy(update={"error": "; ".join(metrics.errors)})
        metrics.record = run
        titles = {h.id: h.title for h in state.get("hits", [])}
        cited = [{"id": cid, "title": titles.get(cid, "")} for cid in run.citations]
        return {
            "error": run.error,
            "tokens": {"tokens_in": run.tokens_in, "tokens_out": run.tokens_out},
            "messages": [
                HumanMessage(question),
                AIMessage(answer, additional_kwargs={"citations": cited}),
            ],
        }

    return {
        "route": route,
        "plan_query": plan_query,
        "retrieve": retrieve,
        "grade_docs": grade_docs,
        "rewrite": rewrite,
        "generate": generate,
        "check_citations": check_citations_node,
        "record_run": record_run,
        "refuse": refuse,
        "fetch_stats": fetch_stats,
        "fetch_paper": fetch_paper,
    }
