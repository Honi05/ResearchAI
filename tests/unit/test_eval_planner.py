from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from radar.config import Settings
from radar.evals import planner as planner_mod
from radar.models import Filters


class _State(TypedDict, total=False):
    question: str
    filters: Filters
    query: str
    timings: Annotated[list[Any], operator.add]


def _toy_graph(rewrite: str) -> Any:
    async def plan_query(state: _State, config: RunnableConfig) -> dict[str, Any]:
        assert isinstance(state["filters"], Filters)
        return {"query": rewrite.format(q=state["question"]), "timings": ["t"]}

    g = StateGraph(_State)
    g.add_node("plan_query", plan_query)
    g.add_edge(START, "plan_query")
    g.add_edge("plan_query", END)
    return g.compile()


@pytest.mark.parametrize(
    ("rewrite", "expected"), [("{q} rag llm", "what is rag? rag llm"), ("  ", "what is rag?")]
)
async def test_graph_query_planner_runs_only_plan_query(
    monkeypatch: pytest.MonkeyPatch, rewrite: str, expected: str
) -> None:
    captured: dict[str, Any] = {}

    def fake_build_graph(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return _toy_graph(rewrite)

    monkeypatch.setattr(planner_mod, "build_graph", fake_build_graph)
    settings = Settings(model="fake:planner")
    plan = planner_mod.graph_query_planner(model=object(), settings=settings)  # type: ignore[arg-type]
    assert await plan("what is rag?") == expected
    assert captured["model_name"] == "fake:planner"
    with pytest.raises(Exception, match="must not call"):
        await captured["tools"].search_papers("x")


async def test_graph_query_planner_against_real_graph() -> None:
    import json

    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    payload = {"query": "rag survey", "resolved_question": "What is RAG?"}
    model = GenericFakeChatModel(messages=iter([AIMessage(content=json.dumps(payload))]))
    plan = planner_mod.graph_query_planner(model, Settings(model="fake:planner"))
    assert await plan("what is rag?") == "rag survey"
