import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from radar.llm.claude_code import (
    DEFAULT_SYSTEM_PROMPT,
    ClaudeCodeChatModel,
    ClaudeCodeError,
    messages_to_prompt,
    parse_cli_output,
)

FAKE_CLI = Path(__file__).resolve().parents[1] / "fixtures" / "fake_claude.py"


def fake_model(**kwargs: object) -> ClaudeCodeChatModel:
    return ClaudeCodeChatModel(
        model="haiku", cli_path=sys.executable, cli_args_prefix=[str(FAKE_CLI)], **kwargs
    )


def test_single_human_message_is_sent_verbatim() -> None:
    system, prompt = messages_to_prompt([SystemMessage("Be terse."), HumanMessage("hi")])
    assert system == "Be terse."
    assert prompt == "hi"


def test_multi_turn_becomes_transcript_and_default_system() -> None:
    system, prompt = messages_to_prompt([HumanMessage("q1"), AIMessage("a1"), HumanMessage("q2")])
    assert system == DEFAULT_SYSTEM_PROMPT
    assert "User: q1\n\nAssistant: a1\n\nUser: q2" in prompt
    assert prompt.endswith(
        "Reply as the Assistant to the last User message. Output only the reply."
    )


def test_parse_cli_output_counts_cache_tokens() -> None:
    stdout = json.dumps(
        {
            "is_error": False,
            "result": "hello",
            "usage": {
                "input_tokens": 5,
                "cache_creation_input_tokens": 10,
                "cache_read_input_tokens": 1,
                "output_tokens": 2,
            },
            "session_id": "s",
        }
    )
    text, usage, meta = parse_cli_output(stdout, 0, "")
    assert text == "hello"
    assert usage["input_tokens"] == 16
    assert usage["output_tokens"] == 2
    assert usage["total_tokens"] == 18
    assert meta == {"session_id": "s"}


def test_parse_cli_output_is_error_raises_with_message() -> None:
    stdout = json.dumps({"is_error": True, "result": "bad model"})
    with pytest.raises(ClaudeCodeError, match="bad model"):
        parse_cli_output(stdout, 1, "")


def test_parse_cli_output_non_json_raises() -> None:
    with pytest.raises(ClaudeCodeError, match="non-JSON"):
        parse_cli_output("oops", 0, "")


def test_missing_cli_gives_clear_error() -> None:
    model = ClaudeCodeChatModel(cli_path="definitely-not-a-real-claude-binary")
    with pytest.raises(ClaudeCodeError, match="not found on PATH"):
        model.invoke("hi")


async def test_async_call_passes_flags_stdin_and_system_file() -> None:
    model = fake_model()
    reply = await model.ainvoke(
        [SystemMessage('Line 1 "quoted" 100% ^caret & amp\nLine 2'), HumanMessage("héllo")]
    )
    payload = json.loads(reply.content)  # fake CLI echoes what it received
    argv = payload["argv"]
    assert argv[:5] == ["-p", "--output-format", "json", "--model", "haiku"]
    assert argv[argv.index("--tools") + 1] == ""
    assert "--no-session-persistence" in argv
    assert payload["stdin"] == "héllo"
    assert payload["system"] == 'Line 1 "quoted" 100% ^caret & amp\nLine 2'
    assert isinstance(reply, AIMessage)
    assert reply.usage_metadata is not None
    assert reply.usage_metadata["input_tokens"] == 127
    assert reply.usage_metadata["output_tokens"] == 3
    assert reply.response_metadata["session_id"] == "fake-session"


def test_sync_call_works_too() -> None:
    reply = fake_model().invoke("ping")
    assert json.loads(reply.content)["stdin"] == "ping"


@pytest.mark.parametrize(
    ("mode", "match"),
    [
        ("error", "issue with the selected model"),
        ("garbage", "non-JSON"),
        ("crash", "something broke"),
    ],
)
async def test_cli_failures_raise(monkeypatch: pytest.MonkeyPatch, mode: str, match: str) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
    with pytest.raises(ClaudeCodeError, match=match):
        await fake_model().ainvoke("hi")


async def test_timeout_kills_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "sleep")
    with pytest.raises(ClaudeCodeError, match="timed out"):
        await fake_model(timeout_s=1.0).ainvoke("hi")


async def test_stop_sequence_truncates() -> None:
    reply = await fake_model().ainvoke("abc", stop=['"system"'])
    assert '"system"' not in reply.content


def test_structured_output_not_supported() -> None:
    from pydantic import BaseModel

    class Foo(BaseModel):
        x: int

    with pytest.raises(NotImplementedError):
        fake_model().with_structured_output(Foo)


def test_cli_resolved_via_which_for_windows_cmd_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    import radar.llm.claude_code as cc

    shim = r"C:\Users\me\AppData\Roaming\npm\claude.CMD"
    monkeypatch.setattr(cc.shutil, "which", lambda name: shim if name == "claude" else None)
    command = ClaudeCodeChatModel().build_command("sys.txt")
    assert command[0] == shim
    assert command[command.index("--system-prompt-file") + 1] == "sys.txt"


def test_sync_timeout_returns_promptly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "sleep")
    start = time.monotonic()
    with pytest.raises(ClaudeCodeError, match="timed out"):
        fake_model(timeout_s=1.0).invoke("hi")
    assert time.monotonic() - start < 10


async def test_async_timeout_returns_promptly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "sleep")
    start = time.monotonic()
    with pytest.raises(ClaudeCodeError, match="timed out"):
        await fake_model(timeout_s=1.0).ainvoke("hi")
    assert time.monotonic() - start < 10


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, check=False
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


async def test_cancellation_kills_child(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pid_file = tmp_path / "pid.txt"
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "sleep")
    monkeypatch.setenv("FAKE_CLAUDE_PID_FILE", str(pid_file))
    task = asyncio.create_task(fake_model(timeout_s=60).ainvoke("hi"))
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text(encoding="utf-8"):
            break
        await asyncio.sleep(0.1)
    pid = int(pid_file.read_text(encoding="utf-8"))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    for _ in range(50):
        if not _pid_alive(pid):
            break
        await asyncio.sleep(0.1)
    assert not _pid_alive(pid)


@pytest.mark.parametrize("name", ["son net", "a&b", 'x"y', "%PATH%", "a^b", ""])
def test_invalid_model_name_rejected(name: str) -> None:
    with pytest.raises(ValueError):
        ClaudeCodeChatModel(model=name)
