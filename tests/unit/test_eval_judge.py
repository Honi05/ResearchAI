from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from radar.evals.judge import JUDGE_RUBRIC, LLMJudge, build_judge_messages
from radar.testing.fakes import sample_paper

PAPER = sample_paper(
    "2406.00001", "RAG survey", "We survey retrieval augmented generation.", ["cs.CL"]
)


def _json_model(*payloads: dict[str, Any]) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=json.dumps(p)) for p in payloads]))


def test_build_judge_messages_contains_rubric_points_and_abstracts() -> None:
    system, human = build_judge_messages(
        question="What is RAG?",
        key_points=["retrieval + generation"],
        answer="RAG is X [2406.00001].",
        cited=[PAPER],
    )
    assert system.content == JUDGE_RUBRIC
    body = str(human.content)
    assert "- retrieval + generation" in body
    assert "[2406.00001] RAG survey" in body and "We survey retrieval" in body
    assert body.rstrip().endswith("RAG is X [2406.00001].")
    _, empty = build_judge_messages(question="q", key_points=[], answer="a", cited=[])
    assert "(no cited abstracts)" in str(empty.content) and "- (none)" in str(empty.content)


async def test_llm_judge_parses_verdict() -> None:
    judge = LLMJudge(
        _json_model({"correctness": 0.75, "faithfulness": 1.0, "rationale": "good"}),
        model_name="fake:judge",
    )
    verdict = await judge.judge(
        question="q", key_points=["k"], answer="a [2406.00001]", cited=[PAPER]
    )
    assert (verdict.correctness, verdict.faithfulness, verdict.rationale) == (0.75, 1.0, "good")


async def test_llm_judge_forces_zero_faithfulness_without_citations() -> None:
    judge = LLMJudge(
        _json_model({"correctness": 0.5, "faithfulness": 1.0, "rationale": "r"}),
        model_name="fake:judge",
    )
    verdict = await judge.judge(question="q", key_points=["k"], answer="a", cited=[])
    assert verdict.faithfulness == 0.0 and verdict.correctness == 0.5
