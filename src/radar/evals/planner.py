"""Run the graph's own `plan_query` node in isolation, for the retrieval comparison."""

from __future__ import annotations

from datetime import date

from langchain_core.language_models import BaseChatModel

from radar.config import Settings
from radar.evals.runner import QueryPlanner
from radar.graph.build import build_graph
from radar.graph.recorder import MemoryRunRecorder
from radar.graph.state import initial_state
from radar.mcp_client import RadarToolError
from radar.models import Hit, KBStats, Paper


class _NoRetrievalTools:
    """plan_query never retrieves; any call here is a bug."""

    tool_ms: float = 0.0

    async def search_papers(
        self,
        query: str,
        k: int = 5,
        *,
        categories: list[str] | None = None,
        since: date | None = None,
    ) -> list[Hit]:
        raise RadarToolError("plan_query must not call search_papers")

    async def get_paper(self, paper_id: str) -> Paper | None:
        raise RadarToolError("plan_query must not call get_paper")

    async def kb_stats(self) -> KBStats:
        raise RadarToolError("plan_query must not call kb_stats")


def graph_query_planner(model: BaseChatModel, settings: Settings) -> QueryPlanner:
    """A QueryPlanner that runs exactly the compiled graph's `plan_query` node."""
    graph = build_graph(
        model=model,
        tools=_NoRetrievalTools(),
        recorder=MemoryRunRecorder(),
        settings=settings,
        model_name=settings.model,
    )
    node = graph.nodes["plan_query"].bound

    async def plan(question: str) -> str:
        state = {**initial_state(question, "eval-planner"), "messages": []}
        update = await node.ainvoke(state, {"configurable": {}})
        query = update.get("query") if isinstance(update, dict) else None
        return query if isinstance(query, str) and query.strip() else question

    return plan
