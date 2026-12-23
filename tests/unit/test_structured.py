from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from radar.llm.structured import StructuredOutputError, astructured, extract_json
from radar.testing.fakes import ScriptedChatModel


class Answer(BaseModel):
    answer: str
    score: int


def test_extract_json_handles_fences_and_prose() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json('Sure! {"a": 1} hope that helps') == '{"a": 1}'
    assert extract_json("no json") == "no json"


async def test_json_path_parses_first_reply() -> None:
    model = ScriptedChatModel(responses=['```json\n{"answer": "x", "score": 3}\n```'])
    out = await astructured(model, Answer, [SystemMessage("sys"), HumanMessage("q")])
    assert out == Answer(answer="x", score=3)
    prompt = model.prompt_texts()[0]
    assert "sys" in prompt
    assert "JSON Schema" in prompt  # instructions merged into the system message
    assert len(model.calls) == 1


async def test_one_repair_retry_then_success() -> None:
    model = ScriptedChatModel(responses=['{"answer": "x"}', '{"answer": "x", "score": 1}'])
    out = await astructured(model, Answer, [HumanMessage("q")])
    assert out.score == 1
    assert len(model.calls) == 2
    repair_prompt = model.prompt_texts()[1]
    assert "could not be parsed" in repair_prompt
    assert "score" in repair_prompt  # the validation error names the missing field


async def test_two_bad_replies_raise_structured_output_error() -> None:
    model = ScriptedChatModel(responses=["nope", "still nope"])
    with pytest.raises(StructuredOutputError) as info:
        await astructured(model, Answer, [HumanMessage("q")])
    assert info.value.raw == "still nope"
    assert len(model.calls) == 2


async def test_llm_exception_becomes_structured_output_error() -> None:
    model = ScriptedChatModel(responses=[RuntimeError("cli exploded")])
    with pytest.raises(StructuredOutputError, match="cli exploded"):
        await astructured(model, Answer, [HumanMessage("q")])


class NativeModel(FakeMessagesListChatModel):
    """Pretends to support native structured output."""

    native_result: Any = None

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        from langchain_core.runnables import RunnableLambda

        result = self.native_result

        def run(_: Any) -> Any:
            if isinstance(result, Exception):
                raise result
            return result

        return RunnableLambda(run)


async def test_native_path_used_when_supported() -> None:
    model = NativeModel(responses=[], native_result=Answer(answer="n", score=9))
    assert await astructured(model, Answer, [HumanMessage("q")]) == Answer(answer="n", score=9)


async def test_native_dict_result_is_validated() -> None:
    model = NativeModel(responses=[], native_result={"answer": "d", "score": 2})
    assert (await astructured(model, Answer, [HumanMessage("q")])).answer == "d"


async def test_native_failure_falls_back_to_json_mode() -> None:
    model = NativeModel(
        responses=[AIMessage('{"answer": "fallback", "score": 0}')],
        native_result=ValueError("tool call missing"),
    )
    assert (await astructured(model, Answer, [HumanMessage("q")])).answer == "fallback"
