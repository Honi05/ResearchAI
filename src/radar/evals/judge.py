"""LLM-as-judge for answer correctness and faithfulness, with a published rubric."""

from __future__ import annotations

from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from radar.llm.structured import astructured
from radar.models import Paper
from radar.tracing.timing import LLMTimingCallback, RunMetrics

JUDGE_RUBRIC = """\
You grade answers produced by a research assistant over a corpus of arXiv abstracts.

correctness (0.0-1.0) - compare the ANSWER with the KEY POINTS only:
  1.0  every key point is stated or clearly implied, and nothing contradicts them
  0.75 most key points covered, minor omissions, no contradictions
  0.5  about half of the key points covered, or one minor factual error
  0.25 one key point covered, or a major factual error
  0.0  no key point covered, the answer refuses, or it contradicts the key points

faithfulness (0.0-1.0) - compare the ANSWER with the CITED ABSTRACTS only:
  1.0  every factual claim is supported by a cited abstract
  0.75 one minor claim is unsupported
  0.5  several claims are unsupported but the core claim is supported
  0.25 the core claim is unsupported by the cited abstracts
  0.0  no cited abstracts, or the claims contradict them

Grade each dimension independently. Use only the values 0.0, 0.25, 0.5, 0.75, 1.0.
Give a one or two sentence rationale."""


class JudgeVerdict(BaseModel):
    correctness: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class Judge(Protocol):
    async def judge(
        self, *, question: str, key_points: list[str], answer: str, cited: list[Paper]
    ) -> JudgeVerdict: ...


def build_judge_messages(
    *, question: str, key_points: list[str], answer: str, cited: list[Paper]
) -> list[BaseMessage]:
    points = "\n".join(f"- {p}" for p in key_points) or "- (none)"
    abstracts = (
        "\n\n".join(f"[{p.id}] {p.title}\n{p.abstract}" for p in cited) or "(no cited abstracts)"
    )
    body = (
        f"QUESTION:\n{question}\n\nKEY POINTS:\n{points}\n\n"
        f"CITED ABSTRACTS:\n{abstracts}\n\nANSWER:\n{answer}"
    )
    return [SystemMessage(JUDGE_RUBRIC), HumanMessage(body)]


class LLMJudge:
    """Judge backed by a separately configured chat model (settings.judge_model)."""

    def __init__(self, model: BaseChatModel, *, model_name: str) -> None:
        self._model = model
        self.model_name = model_name
        self.metrics = RunMetrics()

    async def judge(
        self, *, question: str, key_points: list[str], answer: str, cited: list[Paper]
    ) -> JudgeVerdict:
        messages = build_judge_messages(
            question=question, key_points=key_points, answer=answer, cited=cited
        )
        verdict = await astructured(
            self._model,
            JudgeVerdict,
            messages,
            config={"callbacks": [LLMTimingCallback(self.metrics)], "tags": ["judge"]},
        )
        if not cited:  # rubric: nothing cited -> nothing to be faithful to
            verdict = verdict.model_copy(update={"faithfulness": 0.0})
        return verdict
