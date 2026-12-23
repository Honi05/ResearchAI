"""ReAct baseline: a prebuilt LangChain agent over the same MCP tools as the graph.

`langgraph.prebuilt.create_react_agent` is deprecated in langgraph 1.x; its replacement is
`langchain.agents.create_agent` (same model/tools loop, nodes named "model" and "tools").
We report those steps as "agent" and "tools" in node timings and events.

`open_runtime(settings, variant="react")` (Plan 04) calls `build_react_runtime(...)`.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import AsyncGenerator, Sequence
from datetime import UTC, date, datetime
from typing import Any, cast

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from radar.config import Settings
from radar.graph.citations import check_citations, find_arxiv_ids
from radar.graph.events import GraphEvent, error_event, final_event
from radar.graph.recorder import RunRecorder
from radar.graph.runtime import Runtime, new_thread_id
from radar.llm._text import content_text
from radar.mcp_client import RadarToolError, RadarTools
from radar.models import NodeTiming, RunRecord
from radar.tracing.langsmith import run_config
from radar.tracing.timing import LLMTimingCallback, RunMetrics

logger = logging.getLogger(__name__)

REACT_SYSTEM_PROMPT = """You are Research Radar, an assistant that answers questions about \
recent arXiv papers stored in a local knowledge base.

Rules:
- Use the tools to find evidence. Call `search_papers` with a concise keyword query \
(BM25 keyword search, not semantic search). Use `get_paper` when the user names an arXiv id \
and `kb_stats` for questions about the knowledge base itself.
- Answer ONLY from tool results. Cite every claim with the arXiv id in square brackets, \
e.g. [2406.01234]. Never cite an id that did not appear in a tool result.
- If the tools return nothing relevant, say that the knowledge base has insufficient \
evidence to answer. Do not guess.
- If the question is not about research papers or the knowledge base, reply that it is \
out of scope for Research Radar.
- Keep the answer under 200 words."""

NODE_NAMES: dict[str, str] = {"model": "agent", "tools": "tools"}
RETRIEVAL_TOOLS: frozenset[str] = frozenset({"search_papers", "get_paper"})
DEFAULT_RECURSION_LIMIT = 12
_JSON_ID_RE = re.compile(r'"id"\s*:\s*"([^"]+)"')


class ReactUnsupportedModelError(ValueError):
    """Raised when the chat model cannot do native tool calling."""


def _ids_from_structured(value: Any) -> list[str]:
    if isinstance(value, dict):
        if isinstance(value.get("result"), list):
            return _ids_from_structured(value["result"])
        paper_id = value.get("id")
        return [paper_id] if isinstance(paper_id, str) else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(_ids_from_structured(item))
        return out
    return []


def ids_from_tool_message(message: ToolMessage) -> list[str]:
    """Paper ids returned by a successful search_papers/get_paper call, in rank order."""
    if message.name not in RETRIEVAL_TOOLS or message.status == "error":
        return []
    artifact = message.artifact
    if isinstance(artifact, dict) and artifact.get("structured_content") is not None:
        return _ids_from_structured(artifact["structured_content"])
    text = content_text(message.content)
    try:
        return _ids_from_structured(json.loads(text))
    except ValueError:
        return list(_JSON_ID_RE.findall(text))


def ensure_tool_calling(model: BaseChatModel, lc_tools: Sequence[BaseTool]) -> None:
    if model._llm_type == "claude-code":
        raise ReactUnsupportedModelError(
            "The ReAct baseline needs native tool calling; the claude-code backend has none. "
            "Use --model anthropic:..., openai:... or ollama:... with --variant react."
        )
    try:
        model.bind_tools(list(lc_tools))
    except NotImplementedError as exc:
        raise ReactUnsupportedModelError(
            f"Model {model._llm_type!r} does not support tool calling (bind_tools)."
        ) from exc


def _tolerant(tool: BaseTool) -> BaseTool:
    # Tool errors (e.g. k out of range) become error ToolMessages instead of crashing the loop.
    return tool.model_copy(update={"handle_tool_error": True})


def build_react_agent(
    model: BaseChatModel,
    lc_tools: Sequence[BaseTool],
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    ensure_tool_calling(model, lc_tools)
    return create_agent(
        model,
        [_tolerant(t) for t in lc_tools],
        system_prompt=REACT_SYSTEM_PROMPT,
        checkpointer=checkpointer,
        name="radar_react",
    )


def langchain_tools_from(tools: RadarTools) -> list[BaseTool]:
    """LangChain tools over any RadarTools, shaped like langchain-mcp-adapters output
    (response_format="content_and_artifact", artifact={"structured_content": ...})."""

    async def search_papers(
        query: str, k: int = 5, categories: list[str] | None = None, since: str | None = None
    ) -> tuple[str, dict[str, Any]]:
        """Search arXiv papers in the knowledge base (BM25 keyword search over titles and
        abstracts). `since` is YYYY-MM-DD. Returns id, title, snippet, score, published."""
        try:
            since_date = date.fromisoformat(since) if since else None
            hits = await tools.search_papers(query, k, categories=categories, since=since_date)
        except (RadarToolError, ValueError) as exc:
            raise ToolException(str(exc)) from exc
        payload = [h.model_dump(mode="json") for h in hits]
        return json.dumps(payload), {"structured_content": {"result": payload}}

    async def get_paper(paper_id: str) -> tuple[str, dict[str, Any]]:
        """Fetch one paper (title, abstract, authors, categories) by versionless arXiv id."""
        try:
            paper = await tools.get_paper(paper_id)
        except RadarToolError as exc:
            raise ToolException(str(exc)) from exc
        if paper is None:
            raise ToolException(f"paper {paper_id} not found")
        payload = paper.model_dump(mode="json")
        return json.dumps(payload), {"structured_content": payload}

    async def kb_stats() -> tuple[str, dict[str, Any]]:
        """Knowledge base statistics: document count, categories, date range, last ingest."""
        try:
            payload = (await tools.kb_stats()).model_dump(mode="json")
        except RadarToolError as exc:
            raise ToolException(str(exc)) from exc
        return json.dumps(payload), {"structured_content": payload}

    return [
        StructuredTool.from_function(
            coroutine=fn, name=fn.__name__, response_format="content_and_artifact"
        )
        for fn in (search_papers, get_paper, kb_stats)
    ]


class ReactRuntime(Runtime):
    """Runtime over the ReAct agent. Events: node* (agent/tools, with duration_ms), then one
    token {"text": answer} + final, or one error. Every run, failed or not, is recorded."""

    def __init__(
        self,
        *,
        agent: CompiledStateGraph[Any, Any, Any, Any],
        tools: RadarTools,
        recorder: RunRecorder,
        model_name: str,
        recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    ) -> None:
        self.variant = "react"
        self.model_name = model_name
        self._agent = agent
        self._tools = tools
        self._recorder = recorder
        self._recursion_limit = recursion_limit

    async def stream(
        self, question: str, thread_id: str | None = None
    ) -> AsyncGenerator[GraphEvent, None]:
        question = question.strip()
        if not question:
            yield error_event("question must not be empty")
            return
        thread_id = thread_id or new_thread_id()
        run_id = str(uuid.uuid4())
        metrics = RunMetrics(tool_ms_start=self._tools.tool_ms)
        config = run_config(
            variant="react",
            model=self.model_name,
            thread_id=thread_id,
            run_id=run_id,
            callbacks=[LLMTimingCallback(metrics)],
        )
        config["recursion_limit"] = self._recursion_limit
        step_t = time.perf_counter()
        step_started = datetime.now(UTC)
        timings: list[NodeTiming] = []
        new_messages: list[BaseMessage] = []
        error: str | None = None
        try:
            async for item in self._agent.astream(
                {"messages": [HumanMessage(question)]}, config, stream_mode="updates"
            ):
                now = time.perf_counter()
                for node, update in cast(dict[str, Any], item).items():
                    name = NODE_NAMES.get(node, node)
                    duration_ms = (now - step_t) * 1000.0
                    timings.append(
                        NodeTiming(node=name, started_at=step_started, duration_ms=duration_ms)
                    )
                    msgs = update.get("messages", []) if isinstance(update, dict) else []
                    new_messages.extend(msgs)
                    yield GraphEvent(
                        type="node",
                        node=name,
                        data={"duration_ms": round(duration_ms, 1), "messages": len(msgs)},
                    )
                # restart the clock after the consumer has handled our events
                step_t = time.perf_counter()
                step_started = datetime.now(UTC)
        except GraphRecursionError:
            error = f"ReAct agent exceeded {self._recursion_limit} steps"
        except Exception as exc:  # recorded on the run and surfaced as the error event
            logger.exception("react run %s failed", run_id)
            error = f"{type(exc).__name__}: {exc}"

        run = self._make_run(
            run_id=run_id,
            thread_id=thread_id,
            question=question,
            timings=timings,
            messages=new_messages,
            metrics=metrics,
            error=error,
        )
        self._recorder.record(run)
        if error is not None:
            yield error_event(error, run_id=run_id, thread_id=thread_id)
            return
        yield GraphEvent(type="token", node="agent", data={"text": run.answer})
        yield final_event(run)

    def _make_run(
        self,
        *,
        run_id: str,
        thread_id: str,
        question: str,
        timings: list[NodeTiming],
        messages: list[BaseMessage],
        metrics: RunMetrics,
        error: str | None,
    ) -> RunRecord:
        retrieved: dict[str, None] = {}
        answer = ""
        for msg in messages:
            if isinstance(msg, ToolMessage):
                for paper_id in ids_from_tool_message(msg):
                    retrieved.setdefault(paper_id, None)
            elif isinstance(msg, AIMessage) and not msg.tool_calls:
                answer = content_text(msg.content)
        kept, flagged = check_citations(find_arxiv_ids(answer), retrieved)
        agent_ms = sum(t.duration_ms for t in timings if t.node == "agent")
        return RunRecord(
            run_id=run_id,
            thread_id=thread_id,
            variant="react",
            question=question,
            answer=answer if answer or error is None else f"Error: {error}",
            retrieved_ids=list(retrieved),
            citations=kept,
            flagged_citations=flagged,
            intent=None,
            model=self.model_name,
            created_at=metrics.started_at,
            total_ms=metrics.elapsed_ms(),
            llm_ms=metrics.llm_ms or agent_ms,
            tool_ms=max(0.0, self._tools.tool_ms - metrics.tool_ms_start),
            tokens_in=metrics.tokens_in,
            tokens_out=metrics.tokens_out,
            error=error,
            node_timings=timings,
        )


def build_react_runtime(
    *,
    model: BaseChatModel,
    tools: RadarTools,
    lc_tools: Sequence[BaseTool] | None,
    recorder: RunRecorder,
    settings: Settings,
    model_name: str,
    checkpointer: BaseCheckpointSaver[Any] | None,
) -> Runtime:
    """Plan 04 hook for `open_runtime(variant="react")`. `lc_tools` are the MCP LangChain
    tools, or None when `tools` was injected (tests), in which case we wrap `tools`."""
    del settings  # part of the hook signature; nothing settings-specific is needed yet
    agent = build_react_agent(
        model, lc_tools if lc_tools is not None else langchain_tools_from(tools), checkpointer
    )
    return ReactRuntime(agent=agent, tools=tools, recorder=recorder, model_name=model_name)
