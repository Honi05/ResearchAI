"""Stand-in for the `claude` CLI used by ClaudeCodeChatModel tests.

Invoked as: python fake_claude.py -p --output-format json --model M --system-prompt-file F ...
Behaviour is selected with the FAKE_CLAUDE_MODE environment variable:
  echo (default) - result is JSON describing argv, stdin and the system prompt file
  error          - is_error=true, exit code 1 (like an unknown model)
  garbage        - non-JSON stdout, exit code 0
  crash          - nothing on stdout, message on stderr, exit code 2
  sleep          - sleeps 30 s (timeout tests)
"""

import json
import os
import sys
import time


def main() -> int:
    mode = os.environ.get("FAKE_CLAUDE_MODE", "echo")
    args = sys.argv[1:]
    pid_file = os.environ.get("FAKE_CLAUDE_PID_FILE")
    if pid_file:
        with open(pid_file, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
    stdin = sys.stdin.buffer.read().decode("utf-8")
    if mode == "sleep":
        time.sleep(30)
        return 0
    if mode == "garbage":
        sys.stdout.write("this is not json")
        return 0
    if mode == "crash":
        sys.stderr.write("fatal: something broke\n")
        return 2
    system = ""
    if "--system-prompt-file" in args:
        path = args[args.index("--system-prompt-file") + 1]
        with open(path, encoding="utf-8") as fh:
            system = fh.read()
    if mode == "error":
        payload = {
            "type": "result",
            "is_error": True,
            "result": "There's an issue with the selected model",
            "usage": {},
        }
        sys.stdout.write(json.dumps(payload))
        return 1
    result = json.dumps({"argv": args, "stdin": stdin, "system": system}, ensure_ascii=False)
    payload = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": result,
        "session_id": "fake-session",
        "duration_ms": 12,
        "total_cost_usd": 0.0,
        "usage": {
            "input_tokens": 7,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 20,
            "output_tokens": 3,
        },
    }
    sys.stdout.buffer.write(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
