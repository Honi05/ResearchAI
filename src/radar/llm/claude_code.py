"""Chat model adapter over the Claude Code CLI in headless mode (``claude -p``).

Intended for the developer's local, personal use of their own Claude subscription.
Each call spawns one CLI process: expect a few seconds of process overhead per call.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, field_validator

from radar.llm._text import content_text

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant. Follow the user's instructions exactly."


_MODEL_RE = re.compile(r"^[A-Za-z0-9._\-\[\]]+$")


def _kill_tree(proc: Any) -> None:
    """Kill the CLI process and its children (claude.CMD spawns a node child on Windows)."""
    if sys.platform == "win32":
        with contextlib.suppress(OSError):
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False
            )
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()


class ClaudeCodeError(RuntimeError):
    """The Claude Code CLI failed, timed out, or returned an unusable response."""


def messages_to_prompt(messages: list[BaseMessage]) -> tuple[str, str]:
    """Flatten LangChain messages into ``(system_prompt, prompt)`` for one CLI call.

    System messages are joined into the system prompt. A lone human message is sent
    verbatim; anything longer becomes a labelled transcript that ends with an
    instruction to answer the last user message.
    """
    system_parts: list[str] = []
    turns: list[tuple[str, str]] = []
    for message in messages:
        text = content_text(message.content).strip()
        if isinstance(message, SystemMessage):
            if text:
                system_parts.append(text)
        elif isinstance(message, HumanMessage):
            turns.append(("User", text))
        elif isinstance(message, AIMessage):
            turns.append(("Assistant", text))
        else:
            turns.append((message.type.capitalize(), text))
    system = "\n\n".join(system_parts) or DEFAULT_SYSTEM_PROMPT
    if len(turns) == 1 and turns[0][0] == "User":
        return system, turns[0][1]
    transcript = "\n\n".join(f"{role}: {text}" for role, text in turns)
    prompt = (
        "Below is a conversation transcript.\n\n"
        f"{transcript}\n\n"
        "Reply as the Assistant to the last User message. Output only the reply."
    )
    return system, prompt


def parse_cli_output(
    stdout: str, returncode: int, stderr: str
) -> tuple[str, UsageMetadata, dict[str, Any]]:
    """Parse ``claude -p --output-format json`` output into ``(text, usage, metadata)``."""
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        detail = stderr.strip() or stdout.strip()[:300] or "no output"
        raise ClaudeCodeError(
            f"claude CLI returned non-JSON output (exit {returncode}): {detail}"
        ) from exc
    if not isinstance(data, dict):
        raise ClaudeCodeError(f"claude CLI returned unexpected JSON: {stdout[:300]}")
    result = data.get("result")
    if data.get("is_error") or returncode != 0:
        detail = result if isinstance(result, str) and result else stderr.strip()
        raise ClaudeCodeError(f"claude CLI error (exit {returncode}): {detail or 'unknown error'}")
    if not isinstance(result, str):
        raise ClaudeCodeError("claude CLI JSON has no string 'result' field")
    usage_raw = data.get("usage") or {}
    cache_read = int(usage_raw.get("cache_read_input_tokens") or 0)
    cache_creation = int(usage_raw.get("cache_creation_input_tokens") or 0)
    input_tokens = int(usage_raw.get("input_tokens") or 0) + cache_read + cache_creation
    output_tokens = int(usage_raw.get("output_tokens") or 0)
    usage = UsageMetadata(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        input_token_details={"cache_read": cache_read, "cache_creation": cache_creation},
    )
    metadata = {
        key: data[key]
        for key in ("session_id", "duration_ms", "duration_api_ms", "total_cost_usd", "num_turns")
        if key in data
    }
    return result, usage, metadata


def _apply_stop(text: str, stop: list[str] | None) -> str:
    if not stop:
        return text
    positions = [i for i in (text.find(s) for s in stop) if i >= 0]
    return text[: min(positions)] if positions else text


class ClaudeCodeChatModel(BaseChatModel):
    """LangChain chat model that shells out to ``claude -p --output-format json``.

    No native tool calling, so ``with_structured_output`` raises ``NotImplementedError``
    and :func:`radar.llm.structured.astructured` uses its JSON-instruction path.
    """

    model: str = "sonnet"
    cli_path: str = "claude"
    timeout_s: float = 180
    cli_args_prefix: list[str] = Field(default_factory=list)
    """Arguments inserted right after the executable (tests: ``[".../fake_claude.py"]``)."""

    @field_validator("model")
    @classmethod
    def _check_model(cls, value: str) -> str:
        # The name reaches the command line through claude.CMD (cmd.exe): allow no specials.
        if not _MODEL_RE.fullmatch(value):
            raise ValueError(f"invalid model name {value!r}")
        return value

    @property
    def _llm_type(self) -> str:
        return "claude-code"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model}

    def _resolve_cli(self) -> str:
        # shutil.which honours PATHEXT, so "claude" resolves to claude.cmd / claude.exe on Windows.
        resolved = shutil.which(self.cli_path)
        if resolved is None:
            raise ClaudeCodeError(
                f"Claude Code CLI {self.cli_path!r} not found on PATH. Install it "
                "(npm i -g @anthropic-ai/claude-code), set RADAR_CLAUDE_CLI, "
                "or choose another RADAR_MODEL provider."
            )
        return resolved

    def build_command(self, system_prompt_file: str) -> list[str]:
        # The system prompt travels in a file: multi-line text and characters such as
        # % ^ & " are mangled when passed as arguments through claude.cmd on Windows.
        return [
            self._resolve_cli(),
            *self.cli_args_prefix,
            "-p",
            "--output-format",
            "json",
            "--model",
            self.model,
            "--system-prompt-file",
            system_prompt_file,
            "--tools",
            "",
            "--no-session-persistence",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
        ]

    def _result(
        self, stdout: bytes, stderr: bytes, returncode: int, stop: list[str] | None
    ) -> ChatResult:
        text, usage, metadata = parse_cli_output(
            stdout.decode("utf-8", errors="replace"),
            returncode,
            stderr.decode("utf-8", errors="replace"),
        )
        message = AIMessage(
            content=_apply_stop(text, stop),
            usage_metadata=usage,
            response_metadata={"model_name": self.model, **metadata},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system, prompt = messages_to_prompt(messages)
        with tempfile.TemporaryDirectory(prefix="radar-cc-", ignore_cleanup_errors=True) as tmp:
            system_file = os.path.join(tmp, "system.txt")
            with open(system_file, "w", encoding="utf-8") as fh:
                fh.write(system)
            proc = subprocess.Popen(
                self.build_command(system_file),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmp,
            )
            try:
                stdout, stderr = proc.communicate(prompt.encode("utf-8"), timeout=self.timeout_s)
            except subprocess.TimeoutExpired as exc:
                _kill_tree(proc)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.communicate(timeout=5)
                raise ClaudeCodeError(f"claude CLI timed out after {self.timeout_s}s") from exc
            except BaseException:
                _kill_tree(proc)
                raise
        return self._result(stdout, stderr, proc.returncode, stop)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system, prompt = messages_to_prompt(messages)
        with tempfile.TemporaryDirectory(prefix="radar-cc-", ignore_cleanup_errors=True) as tmp:
            system_file = os.path.join(tmp, "system.txt")
            with open(system_file, "w", encoding="utf-8") as fh:
                fh.write(system)
            command = self.build_command(system_file)
            try:
                proc = await asyncio.create_subprocess_exec(
                    *command,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=tmp,
                )
            except NotImplementedError:
                # Windows SelectorEventLoop has no subprocess support: use a worker thread.
                return await asyncio.to_thread(self._generate, messages, stop)
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(prompt.encode("utf-8")), timeout=self.timeout_s
                )
            except TimeoutError as exc:
                _kill_tree(proc)
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=5)
                raise ClaudeCodeError(f"claude CLI timed out after {self.timeout_s}s") from exc
            except BaseException:  # includes CancelledError: never leak the CLI process
                if proc.returncode is None:
                    _kill_tree(proc)
                raise
            returncode = proc.returncode if proc.returncode is not None else -1
        return self._result(stdout, stderr, returncode, stop)
