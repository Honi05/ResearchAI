"""Render the compiled Research Radar StateGraph as a Mermaid flowchart.

The graph is compiled with inert dependencies (a fake chat model, no-op MCP tools,
an in-memory recorder) and never invoked, so this needs no network, LLM or KB.
Used by `scripts/export_graph.py` to keep the README diagram in sync with the code.
"""

from __future__ import annotations

from datetime import date

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from radar.config import Settings
from radar.graph.build import build_graph
from radar.graph.recorder import MemoryRunRecorder
from radar.models import Hit, KBStats, Paper


class _InertTools:
    """`RadarTools` implementation that is never called (the graph is only compiled)."""

    def __init__(self) -> None:
        self.tool_ms: float = 0.0

    async def search_papers(
        self,
        query: str,
        k: int = 5,
        *,
        categories: list[str] | None = None,
        since: date | None = None,
    ) -> list[Hit]:
        return []

    async def get_paper(self, paper_id: str) -> Paper | None:
        return None

    async def kb_stats(self) -> KBStats:
        return KBStats(
            doc_count=0,
            avg_doc_len=0.0,
            categories={},
            earliest_published=None,
            latest_published=None,
            last_ingest=None,
        )


def graph_mermaid() -> str:
    """Return `draw_mermaid()` output for the production graph topology."""
    graph = build_graph(
        model=FakeListChatModel(responses=["{}"]),
        tools=_InertTools(),
        recorder=MemoryRunRecorder(),
        settings=Settings(),
        model_name="diagram",
        checkpointer=None,
    )
    return graph.get_graph().draw_mermaid()
