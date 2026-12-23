"""Provider-agnostic chat model factory: ``"<provider>:<model>"`` -> ``BaseChatModel``."""

from __future__ import annotations

import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from radar.llm.claude_code import ClaudeCodeChatModel

PROVIDERS: tuple[str, ...] = ("claude-code", "ollama", "anthropic", "openai")


def parse_model_spec(spec: str) -> tuple[str, str]:
    """Split ``"provider:model"`` on the first colon (``ollama:llama3.1:8b`` keeps its tag)."""
    provider, sep, name = spec.strip().partition(":")
    if not sep or not name:
        raise ValueError(f"Model spec must look like '<provider>:<model>', got {spec!r}")
    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown model provider {provider!r}; expected one of {', '.join(PROVIDERS)}"
        )
    return provider, name


def get_chat_model(spec: str) -> BaseChatModel:
    provider, name = parse_model_spec(spec)
    if provider == "claude-code":
        return ClaudeCodeChatModel(
            model=name, cli_path=os.environ.get("RADAR_CLAUDE_CLI", "claude")
        )
    model = init_chat_model(name, model_provider=provider, temperature=0)
    if not isinstance(model, BaseChatModel):  # a configurable wrapper is not expected here
        raise TypeError(
            f"init_chat_model returned {type(model).__name__}, expected a BaseChatModel"
        )
    return model
