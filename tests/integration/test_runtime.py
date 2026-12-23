"""open_runtime wiring: real AsyncSqliteSaver on a temp file, injected fakes."""

import json
import logging
from pathlib import Path

import pytest

from radar.config import Settings
from radar.graph.recorder import MemoryRunRecorder
from radar.graph.runtime import RadarRunError, open_runtime
from radar.models import Filters, Hit, NodeTiming
from radar.testing.fakes import FakeRadarTools, ScriptedChatModel, make_hit, make_paper

A, B = "2401.00001", "2401.00002"


def script() -> list[str]:
    return [
        json.dumps({"intent": "search"}),
        json.dumps({"query": "q"}),
        json.dumps({"relevant_ids": [A, B]}),
        json.dumps({"answer": f"Yes [{A}]", "citations": [A]}),
    ]


def settings_for(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        model="scripted:test",
        db_path=tmp_path / "radar.db",
        checkpoint_path=tmp_path / "nested" / "checkpoints.db",
    )


def tools() -> FakeRadarTools:
    return FakeRadarTools(
        search_results=[[make_hit(A), make_hit(B)]], papers={A: make_paper(A), B: make_paper(B)}
    )


async def test_thread_survives_runtime_restart(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = settings_for(tmp_path)
    recorder = MemoryRunRecorder()
    async with open_runtime(
        settings, model=ScriptedChatModel(responses=script()), tools=tools(), recorder=recorder
    ) as runtime:
        first = await runtime.ask("First question?", thread_id="persist")
    assert settings.checkpoint_path.exists()

    model = ScriptedChatModel(responses=script())
    caplog.set_level(logging.WARNING)
    async with open_runtime(settings, model=model, tools=tools(), recorder=recorder) as runtime:
        second = await runtime.ask("Follow-up?", thread_id="persist")

    assert "User: First question?" in model.prompt_texts()[0]
    assert first.model == second.model == "scripted:test"
    assert [r.thread_id for r in recorder.runs] == ["persist", "persist"]
    assert "unregistered type" not in caplog.text  # radar.models types are allow-listed


async def test_react_variant_needs_plan_05(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="react"):
        async with open_runtime(
            settings_for(tmp_path),
            variant="react",
            model=ScriptedChatModel(),
            tools=tools(),
            recorder=MemoryRunRecorder(),
        ):
            pass


async def test_ask_raises_on_error_event(tmp_path: Path) -> None:
    async with open_runtime(
        settings_for(tmp_path),
        model=ScriptedChatModel(),
        tools=tools(),
        recorder=MemoryRunRecorder(),
    ) as runtime:
        with pytest.raises(RadarRunError, match="empty"):
            await runtime.ask("")


async def test_unknown_variant_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        async with open_runtime(settings_for(tmp_path), variant="nope"):  # type: ignore[arg-type]
            pass


@pytest.mark.filterwarnings("error")
async def test_two_turn_thread_restores_radar_types(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    async with open_runtime(
        settings_for(tmp_path),
        model=ScriptedChatModel(responses=script() + script()),
        tools=tools(),
        recorder=MemoryRunRecorder(),
    ) as runtime:
        await runtime.ask("First?", thread_id="w")
        await runtime.ask("Second?", thread_id="w")
        graph = runtime.graph  # type: ignore[attr-defined]
        state = await graph.aget_state({"configurable": {"thread_id": "w"}})
    values = state.values
    assert values["hits"] and all(isinstance(h, Hit) for h in values["hits"])
    assert values["timings"] and all(isinstance(t, NodeTiming) for t in values["timings"])
    assert isinstance(values["filters"], Filters)
    assert "Blocked deserialization" not in caplog.text
