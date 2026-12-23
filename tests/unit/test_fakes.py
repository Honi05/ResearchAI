import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from radar.mcp_client import RadarToolError
from radar.testing.fakes import FakeRadarTools, ScriptedChatModel, make_hit, make_paper


async def test_scripted_model_replies_in_order_and_records_calls() -> None:
    model = ScriptedChatModel(responses=["one", "two"])
    assert (await model.ainvoke([HumanMessage("a")])).content == "one"
    assert (await model.ainvoke([HumanMessage("b")])).content == "two"
    assert model.prompt_texts() == ["a", "b"]


async def test_scripted_model_raises_scripted_exceptions_and_runs_out() -> None:
    model = ScriptedChatModel(responses=[ValueError("boom")])
    with pytest.raises(ValueError, match="boom"):
        await model.ainvoke("x")
    with pytest.raises(AssertionError, match="ran out"):
        await model.ainvoke("x")


def test_scripted_model_has_no_native_structured_output() -> None:
    class Foo(BaseModel):
        x: int

    with pytest.raises(NotImplementedError):
        ScriptedChatModel().with_structured_output(Foo)


async def test_fake_tools_sequence_timing_and_errors() -> None:
    tools = FakeRadarTools(
        search_results=[[make_hit("1")], [make_hit("1"), make_hit("2")]],
        papers={"1": make_paper("1")},
    )
    assert [h.id for h in await tools.search_papers("a")] == ["1"]
    assert [h.id for h in await tools.search_papers("b", k=5)] == ["1", "2"]
    assert [h.id for h in await tools.search_papers("c", k=1)] == ["1"]  # last list repeats
    assert await tools.get_paper("1") is not None
    assert await tools.get_paper("nope") is None
    assert (await tools.kb_stats()).doc_count == 42
    assert tools.tool_ms == 12.0
    failing = FakeRadarTools(search_error=RadarToolError("down"))
    with pytest.raises(RadarToolError):
        await failing.search_papers("a")
