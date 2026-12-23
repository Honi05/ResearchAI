from typing import Any
from uuid import UUID

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from radar.models import NodeTiming
from radar.testing.fakes import ScriptedChatModel
from radar.tracing.langsmith import langsmith_enabled, run_config
from radar.tracing.timing import (
    METRICS_KEY,
    LLMTimingCallback,
    RunMetrics,
    metrics_from_config,
    timed,
)


async def test_callback_accumulates_llm_ms_and_tokens() -> None:
    metrics = RunMetrics()
    model = ScriptedChatModel(responses=["a", "b"], tokens_in=11, tokens_out=4)
    config: RunnableConfig = {"callbacks": [LLMTimingCallback(metrics)]}
    await model.ainvoke([HumanMessage("x")], config=config)
    await model.ainvoke([HumanMessage("y")], config=config)
    assert metrics.llm_calls == 2
    assert metrics.tokens_in == 22
    assert metrics.tokens_out == 8
    assert metrics.llm_ms > 0


async def test_callback_counts_time_of_failed_calls() -> None:
    metrics = RunMetrics()
    model = ScriptedChatModel(responses=[RuntimeError("boom")])
    with pytest.raises(RuntimeError):
        await model.ainvoke("x", config={"callbacks": [LLMTimingCallback(metrics)]})
    assert metrics.llm_calls == 1
    assert metrics.tokens_in == 0
    assert any("boom" in e and e.startswith("llm:") for e in metrics.errors)


async def test_timed_appends_node_timing() -> None:
    @timed("my_node")
    async def node(state: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
        return {"answer": state["q"].upper()}

    update = await node({"q": "hi"}, {})
    assert update["answer"] == "HI"
    [timing] = update["timings"]
    assert isinstance(timing, NodeTiming)
    assert timing.node == "my_node"
    assert timing.duration_ms >= 0
    assert timing.started_at.tzinfo is not None


def test_metrics_from_config_creates_and_stores_when_missing() -> None:
    config: RunnableConfig = {"configurable": {}}
    metrics = metrics_from_config(config)
    assert config["configurable"][METRICS_KEY] is metrics
    assert metrics_from_config(config) is metrics


def test_metrics_from_config_attaches_when_configurable_missing() -> None:
    config: RunnableConfig = {}
    metrics = metrics_from_config(config)
    assert metrics_from_config(config) is metrics
    assert config["configurable"][METRICS_KEY] is metrics


def test_run_config_tags_metadata_and_root_run_id() -> None:
    run_id = "6f1c7d0e-3a7b-4a39-9a4e-0d8c2b9f1e11"
    cfg = run_config(
        variant="graph", model="claude-code:sonnet", thread_id="t1", run_id=run_id, callbacks=[]
    )
    assert cfg["configurable"] == {"thread_id": "t1"}
    assert "variant:graph" in cfg["tags"]
    assert "model:claude-code:sonnet" in cfg["tags"]
    assert cfg["metadata"]["radar_run_id"] == run_id
    assert cfg["run_id"] == UUID(run_id)


def test_run_config_non_uuid_run_id_is_not_root_id() -> None:
    cfg = run_config(variant="react", model="m", thread_id="t", run_id="abc", callbacks=[])
    assert "run_id" not in cfg


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, False),
        ({"LANGSMITH_TRACING": "true"}, False),
        ({"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "k"}, True),
        ({"LANGSMITH_TRACING": "false", "LANGSMITH_API_KEY": "k"}, False),
    ],
)
def test_langsmith_enabled(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], expected: bool
) -> None:
    for key in (
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert langsmith_enabled() is expected
