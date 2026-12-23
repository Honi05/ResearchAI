"""Real Claude Code CLI smoke test. Run explicitly: uv run pytest -m llm"""

import shutil

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from radar.llm.claude_code import ClaudeCodeChatModel
from radar.llm.structured import astructured

pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(shutil.which("claude") is None, reason="claude CLI not installed"),
]


class Word(BaseModel):
    word: str


async def test_real_cli_round_trip_and_structured_output() -> None:
    model = ClaudeCodeChatModel(model="haiku", timeout_s=120)
    reply = await model.ainvoke([SystemMessage("You are terse."), HumanMessage("Reply with: hi")])
    assert "hi" in str(reply.content).lower()
    assert reply.usage_metadata is not None and reply.usage_metadata["output_tokens"] > 0

    out = await astructured(model, Word, [HumanMessage("Give one English word for a cat.")])
    assert out.word.strip()
