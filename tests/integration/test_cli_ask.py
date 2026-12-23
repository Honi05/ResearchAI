"""`radar ask` / `radar chat` with the runtime factory swapped for fakes."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from typer.testing import CliRunner

from radar.cli import app
from radar.config import Settings
from radar.graph import runtime as runtime_module
from radar.graph.build import build_graph
from radar.graph.recorder import MemoryRunRecorder
from radar.graph.runtime import GraphRuntime, Runtime, make_serde
from radar.testing.fakes import FakeRadarTools, ScriptedChatModel, make_hit, make_paper

A, B = "2401.00001", "2401.00002"


def one_run_script() -> list[str]:
    return [
        json.dumps({"intent": "search"}),
        json.dumps({"query": "mamba"}),
        json.dumps({"relevant_ids": [A, B]}),
        json.dumps(
            {"answer": f"Mamba is a state-space model [{A}].", "citations": [A, "9999.99999"]}
        ),
    ]


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"model": ScriptedChatModel(responses=one_run_script() * 2)}
    tools = FakeRadarTools(
        search_results=[[make_hit(A), make_hit(B)]], papers={A: make_paper(A), B: make_paper(B)}
    )
    graph = build_graph(
        model=state["model"],
        tools=tools,
        recorder=MemoryRunRecorder(),
        settings=Settings(_env_file=None),
        model_name="scripted:test",
        checkpointer=InMemorySaver(serde=make_serde()),
    )

    @asynccontextmanager
    async def fake_open_runtime(settings: Settings, **kwargs: Any) -> AsyncIterator[Runtime]:
        state["settings"] = settings
        state["kwargs"] = kwargs
        yield GraphRuntime(graph, tools=tools, model_name=settings.model)

    monkeypatch.setattr(runtime_module, "open_runtime", fake_open_runtime)
    return state


def test_ask_prints_progress_answer_citations_and_timings(fake_runtime: dict[str, Any]) -> None:
    result = CliRunner().invoke(
        app, ["ask", "What is Mamba?", "--thread", "t-1", "--model", "claude-code:haiku"]
    )
    assert result.exit_code == 0, result.output
    out = result.output
    for node in ("route", "plan_query", "retrieve", "grade_docs", "generate"):
        assert node in out
    assert "Mamba is a state-space model" in out
    assert f"https://arxiv.org/abs/{A}" in out
    assert "9999.99999" in out and "Removed citations" in out
    assert "Timing" in out and "total" in out
    assert "thread: t-1" in out
    assert fake_runtime["settings"].model == "claude-code:haiku"
    assert fake_runtime["kwargs"] == {"variant": "graph"}


def test_ask_rejects_bad_model_spec(fake_runtime: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["ask", "q", "--model", "gpt4"])
    assert result.exit_code != 0
    assert "provider" in result.output


def test_ask_rejects_bad_variant(fake_runtime: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["ask", "q", "--variant", "magic"])
    assert result.exit_code != 0


def test_ask_reports_runtime_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def broken(settings: Settings, **kwargs: Any) -> AsyncIterator[Runtime]:
        raise NotImplementedError("variant 'react' needs radar.graph.react_baseline (Plan 05)")
        yield  # pragma: no cover

    monkeypatch.setattr(runtime_module, "open_runtime", broken)
    result = CliRunner().invoke(app, ["ask", "q", "--variant", "react"])
    assert result.exit_code == 1
    assert "Plan 05" in result.output


def test_ask_prints_connection_error_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    from radar.mcp_client import RadarConnectionError

    message = "could not connect to the Research Radar MCP server over streamable HTTP at X"

    @asynccontextmanager
    async def unreachable(settings: Settings, **kwargs: Any) -> AsyncIterator[Runtime]:
        raise RadarConnectionError(message)
        yield  # pragma: no cover

    monkeypatch.setattr(runtime_module, "open_runtime", unreachable)
    result = CliRunner().invoke(app, ["ask", "q"])
    assert result.exit_code == 1
    assert f"error: {message}" in " ".join(result.output.split())
    assert "RadarConnectionError" not in result.output
    assert "Traceback" not in result.output


def test_chat_keeps_one_thread_across_questions(fake_runtime: dict[str, Any]) -> None:
    result = CliRunner().invoke(
        app, ["chat", "--thread", "chat-1"], input="What is Mamba?\nAnd its limits?\nexit\n"
    )
    assert result.exit_code == 0, result.output
    assert result.output.count("thread: chat-1") == 2
    prompts = fake_runtime["model"].prompt_texts()
    assert "User: What is Mamba?" in prompts[4]  # 2nd run's route sees the 1st turn
    assert "radar chat --thread chat-1" in result.output


def test_chat_exits_cleanly_on_eof(fake_runtime: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["chat"], input="")
    assert result.exit_code == 0
    assert "bye" in result.output


async def test_chat_ctrl_c_exits_cleanly(fake_runtime: dict[str, Any]) -> None:
    from rich.console import Console

    from radar.cli_ask import _chat

    def interrupted() -> str:
        raise KeyboardInterrupt

    console = Console(record=True, width=120)
    await _chat(Settings(_env_file=None), "graph", "t-x", console, interrupted)
    assert "resume with: radar chat --thread t-x" in console.export_text()
