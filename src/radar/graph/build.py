"""Assemble the Research Radar StateGraph (spec section 8)."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from radar.config import Settings
from radar.graph.nodes import GraphDeps, make_nodes, make_route_after_grade, route_after_route
from radar.graph.recorder import RunRecorder
from radar.graph.state import RadarState
from radar.mcp_client import RadarTools

RadarGraph = CompiledStateGraph[RadarState, Any, RadarState, RadarState]


def build_graph(
    *,
    model: BaseChatModel,
    tools: RadarTools,
    recorder: RunRecorder,
    settings: Settings,
    model_name: str,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> RadarGraph:
    """Compile the workflow. Nodes reach model/tools/recorder/settings via closure."""
    deps = GraphDeps(
        model=model, tools=tools, recorder=recorder, settings=settings, model_name=model_name
    )
    nodes = make_nodes(deps)
    graph = StateGraph(RadarState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        route_after_route,
        {
            "out_of_scope": "refuse",
            "stats": "fetch_stats",
            "lookup": "fetch_paper",
            "search": "plan_query",
        },
    )
    graph.add_edge("plan_query", "retrieve")
    graph.add_edge("retrieve", "grade_docs")
    graph.add_conditional_edges(
        "grade_docs",
        make_route_after_grade(settings.max_attempts),
        {"generate": "generate", "rewrite": "rewrite"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("fetch_stats", "generate")
    graph.add_edge("fetch_paper", "generate")
    graph.add_edge("generate", "check_citations")
    graph.add_edge("check_citations", "record_run")
    graph.add_edge("refuse", "record_run")
    graph.add_edge("record_run", END)
    return graph.compile(checkpointer=checkpointer)
