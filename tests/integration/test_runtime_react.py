from __future__ import annotations

from pathlib import Path

import pytest

from radar.config import Settings
from radar.graph.react_baseline import ReactRuntime, ReactUnsupportedModelError
from radar.graph.recorder import MemoryRunRecorder
from radar.graph.runtime import open_runtime
from radar.testing.fakes import (
    FakeRadarTools,
    FakeToolCallingModel,
    final_answer,
    make_paper,
    tool_call,
)

A = "2406.00001"


def settings_for(tmp_path: Path, model: str) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        model=model,
        db_path=tmp_path / "radar.db",
        checkpoint_path=tmp_path / "nested" / "checkpoints.db",
    )


async def test_open_runtime_react_variant_answers_and_persists_thread(tmp_path: Path) -> None:
    settings = settings_for(tmp_path, "fake:react")
    tools = FakeRadarTools(papers={A: make_paper(A, "RAG survey")})
    recorder = MemoryRunRecorder()
    model = FakeToolCallingModel(
        responses=[tool_call("get_paper", {"paper_id": A}), final_answer(f"A RAG survey [{A}].")]
    )
    async with open_runtime(
        settings, variant="react", model=model, tools=tools, recorder=recorder
    ) as runtime:
        assert isinstance(runtime, ReactRuntime)
        first = await runtime.ask(f"What is {A} about?", thread_id="persist")
    assert first.variant == "react" and first.model == "fake:react"
    assert first.citations == [A] and first.retrieved_ids == [A]
    assert recorder.runs == [first]
    assert settings.checkpoint_path.exists()

    follow_up = FakeToolCallingModel(responses=[final_answer("It surveys RAG.")])
    async with open_runtime(
        settings, variant="react", model=follow_up, tools=tools, recorder=recorder
    ) as runtime:
        await runtime.ask("And in one sentence?", thread_id="persist")
    humans = [m.content for m in follow_up.received[0] if m.type == "human"]
    assert humans == [f"What is {A} about?", "And in one sentence?"]  # survived restart


async def test_open_runtime_react_refuses_claude_code(tmp_path: Path) -> None:
    with pytest.raises(ReactUnsupportedModelError, match="claude-code"):
        async with open_runtime(
            settings_for(tmp_path, "claude-code:sonnet"),
            variant="react",
            tools=FakeRadarTools(),
            recorder=MemoryRunRecorder(),
        ):
            pass
