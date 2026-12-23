"""Structured output for any chat model: native when supported, JSON-instruction fallback."""

from __future__ import annotations

import json
import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ValidationError

from radar.llm._text import content_text

logger = logging.getLogger(__name__)

JSON_INSTRUCTIONS = (
    "Respond with ONLY a single JSON object - no prose, no markdown code fences - "
    "that validates against this JSON Schema:\n{schema}"
)
REPAIR_INSTRUCTIONS = (
    "Your previous reply could not be parsed: {error}\n"
    "Reply again with ONLY the corrected JSON object."
)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class StructuredOutputError(Exception):
    """The model did not produce output matching the schema (after one repair retry)."""

    def __init__(self, message: str, raw: str | None = None) -> None:
        super().__init__(message)
        self.raw = raw


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may include code fences or prose."""
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return text.strip()
    return text[start : end + 1]


def parse_structured[T: BaseModel](schema: type[T], text: str) -> T:
    """Validate ``text`` (possibly fenced / wrapped in prose) against ``schema``."""
    return schema.model_validate_json(extract_json(text))


def _describe(exc: ValidationError) -> str:
    first = exc.errors()[0]
    location = ".".join(str(part) for part in first["loc"]) or "<root>"
    return f"{location}: {first['msg']}"


def _with_json_instructions[T: BaseModel](
    schema: type[T], messages: list[BaseMessage]
) -> list[BaseMessage]:
    instructions = JSON_INSTRUCTIONS.format(schema=json.dumps(schema.model_json_schema()))
    if messages and isinstance(messages[0], SystemMessage):
        first = content_text(messages[0].content)
        return [SystemMessage(f"{first}\n\n{instructions}"), *messages[1:]]
    return [SystemMessage(instructions), *messages]


async def _invoke_text(
    model: BaseChatModel, messages: list[BaseMessage], config: RunnableConfig | None
) -> str:
    try:
        reply = await model.ainvoke(messages, config=config)
    except Exception as exc:
        raise StructuredOutputError(f"LLM call failed: {exc}") from exc
    return content_text(reply.content)


async def _json_mode[T: BaseModel](
    model: BaseChatModel,
    schema: type[T],
    messages: list[BaseMessage],
    config: RunnableConfig | None,
) -> T:
    prompt = _with_json_instructions(schema, messages)
    raw = await _invoke_text(model, prompt, config)
    try:
        return parse_structured(schema, raw)
    except ValidationError as exc:
        error_text = _describe(exc)
    logger.info("structured output for %s invalid (%s); repairing", schema.__name__, error_text)
    repair = [*prompt, AIMessage(raw), HumanMessage(REPAIR_INSTRUCTIONS.format(error=error_text))]
    raw_retry = await _invoke_text(model, repair, config)
    try:
        return parse_structured(schema, raw_retry)
    except ValidationError as exc:
        raise StructuredOutputError(
            f"{schema.__name__}: invalid output after one repair retry ({_describe(exc)})",
            raw=raw_retry,
        ) from exc


async def astructured[T: BaseModel](
    model: BaseChatModel,
    schema: type[T],
    messages: list[BaseMessage],
    *,
    config: RunnableConfig | None = None,
) -> T:
    """Return ``schema`` parsed from the model's reply to ``messages``.

    Uses ``with_structured_output`` when the model supports it. Models without tool
    calling (``NotImplementedError``) - or a failed native attempt - use a
    JSON-instruction prompt with one repair retry. Raises :class:`StructuredOutputError`
    on final failure, including when the LLM call itself raises.
    """
    try:
        native = model.with_structured_output(schema)
    except NotImplementedError:
        native = None
    if native is not None:
        try:
            result = await native.ainvoke(messages, config=config)
            if isinstance(result, schema):
                return result
            if isinstance(result, dict):
                return schema.model_validate(result)
            logger.warning("native structured output returned %r; using JSON mode", result)
        except NotImplementedError:
            pass
        except Exception as exc:  # any native failure -> JSON fallback
            logger.warning("native structured output failed (%s); using JSON mode", exc)
    return await _json_mode(model, schema, messages, config)
