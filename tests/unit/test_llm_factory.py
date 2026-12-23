from typing import Any

import pytest

from radar.llm import factory
from radar.llm.claude_code import ClaudeCodeChatModel
from radar.llm.factory import get_chat_model, parse_model_spec
from radar.testing.fakes import ScriptedChatModel


def test_parse_spec_splits_on_first_colon() -> None:
    assert parse_model_spec("ollama:llama3.1:8b") == ("ollama", "llama3.1:8b")
    assert parse_model_spec(" claude-code:sonnet ") == ("claude-code", "sonnet")


@pytest.mark.parametrize("spec", ["sonnet", "claude-code:", "gemini:pro", ""])
def test_bad_specs_raise_value_error(spec: str) -> None:
    with pytest.raises(ValueError):
        get_chat_model(spec)


def test_claude_code_spec_builds_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RADAR_CLAUDE_CLI", "my-claude")
    model = get_chat_model("claude-code:haiku")
    assert isinstance(model, ClaudeCodeChatModel)
    assert model.model == "haiku"
    assert model.cli_path == "my-claude"


@pytest.mark.parametrize("provider", ["ollama", "anthropic", "openai"])
def test_other_providers_use_init_chat_model(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    seen: dict[str, Any] = {}

    def fake_init(name: str, **kwargs: Any) -> ScriptedChatModel:
        seen["name"] = name
        seen.update(kwargs)
        return ScriptedChatModel()

    monkeypatch.setattr(factory, "init_chat_model", fake_init)
    model = get_chat_model(f"{provider}:some-model")
    assert isinstance(model, ScriptedChatModel)
    assert seen == {"name": "some-model", "model_provider": provider, "temperature": 0}
