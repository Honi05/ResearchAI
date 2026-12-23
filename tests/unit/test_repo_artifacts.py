"""Sanity checks that deploy config and docs stay in sync with the real code."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

import pytest
import typer
import yaml

from radar.cli import app
from radar.config import Settings
from radar.graph.diagram import graph_mermaid

ROOT = Path(__file__).resolve().parents[2]


def cli_path(tokens: list[str]) -> tuple[list[str], bool]:
    """Walk `tokens` through the Typer command tree.

    Returns (consumed command names, whether the walk ended on a leaf command).
    Groups are detected by duck typing: recent Typer vendors its own click, so
    `isinstance(cmd, click.Group)` is not reliable.
    """
    cmd: Any = typer.main.get_command(app)
    ctx = None
    consumed: list[str] = []
    for tok in tokens:
        if not hasattr(cmd, "get_command"):
            break
        sub = cmd.get_command(ctx, tok)
        if sub is None:
            break
        consumed.append(tok)
        cmd = sub
    return consumed, not hasattr(cmd, "get_command")


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    data = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_compose_has_expected_services_and_profiles(compose: dict[str, Any]) -> None:
    services = compose["services"]
    assert {"seed", "mcp", "web", "ollama", "ollama-pull"} <= set(services)
    assert "profiles" not in services["seed"]  # `docker compose up` must seed by default
    assert services["ollama"]["profiles"] == ["ollama"]
    assert services["ollama-pull"]["profiles"] == ["ollama"]


@pytest.mark.parametrize(
    ("service", "expected_path"),
    [("seed", ["kb", "load"]), ("mcp", ["mcp"]), ("web", ["serve"])],
)
def test_compose_commands_are_real_cli_commands(
    compose: dict[str, Any], service: str, expected_path: list[str]
) -> None:
    command = compose["services"][service]["command"]
    consumed, is_leaf = cli_path(command)
    assert consumed == expected_path
    assert is_leaf


def test_seed_loads_committed_corpus(compose: dict[str, Any]) -> None:
    command = compose["services"]["seed"]["command"]
    assert command[:2] == ["kb", "load"]
    assert (ROOT / command[2]).is_file()


def test_web_talks_to_mcp_over_http(compose: dict[str, Any]) -> None:
    mcp = compose["services"]["mcp"]
    web = compose["services"]["web"]
    assert mcp["command"] == ["mcp", "--http", "0.0.0.0:8765"]
    assert web["environment"]["RADAR_MCP_TRANSPORT"] == "http"
    assert web["environment"]["RADAR_MCP_URL"] == "http://mcp:8765/mcp"
    assert web["depends_on"]["mcp"]["condition"] == "service_healthy"
    assert mcp["depends_on"]["seed"]["condition"] == "service_completed_successfully"


def test_all_radar_services_share_data_volume_and_db_path(compose: dict[str, Any]) -> None:
    for name in ("seed", "mcp", "web"):
        svc = compose["services"][name]
        assert "radar-data:/data" in svc["volumes"]
        assert svc["environment"]["RADAR_DB_PATH"] == "/data/radar.db"


def test_container_default_model_is_not_claude_code(compose: dict[str, Any]) -> None:
    model = compose["services"]["web"]["environment"]["RADAR_MODEL"]
    assert "ollama:llama3.1" in model
    assert "claude-code" not in model


def test_compose_is_read_only_and_local_only(compose: dict[str, Any]) -> None:
    """The MCP server must not expose write tools; nothing may listen beyond localhost."""
    assert "--allow-write" not in compose["services"]["mcp"]["command"]
    published = [
        (name, port) for name, svc in compose["services"].items() for port in svc.get("ports", [])
    ]
    assert published  # mcp and web are published for the host
    for name, port in published:
        spec = port if isinstance(port, str) else str(port.get("host_ip", ""))
        assert spec.startswith("127.0.0.1:") or spec == "127.0.0.1", (name, port)


def test_ci_pins_existing_setup_uv_tag_and_runs_on_default_branches() -> None:
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    uses = [step["uses"] for job in ci["jobs"].values() for step in job["steps"] if "uses" in step]
    setup_uv = [u for u in uses if u.startswith("astral-sh/setup-uv@")]
    assert setup_uv
    # setup-uv publishes only full semver tags since v8: a floating "@v10" does not resolve
    assert all(re.fullmatch(r"astral-sh/setup-uv@v\d+\.\d+\.\d+", u) for u in setup_uv), setup_uv
    triggers = ci[True]  # PyYAML (YAML 1.1) parses the bare key `on` as True
    assert set(triggers["push"]["branches"]) == {"main", "master"}


def test_dockerfile_runs_frozen_no_dev_sync_as_non_root() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "ghcr.io/astral-sh/uv" in dockerfile
    assert "FROM python:3.12-slim" in dockerfile
    assert "uv sync --frozen --no-dev" in dockerfile
    assert "USER radar" in dockerfile
    assert "RADAR_DB_PATH=/data/radar.db" in dockerfile
    assert "HEALTHCHECK" in dockerfile


def test_dockerignore_excludes_secrets_and_local_state() -> None:
    entries = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert {".env", ".venv", ".git", "data/"} <= entries


README = ROOT / "README.md"


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _code_blocks(markdown: str) -> list[str]:
    return re.findall(r"```[a-zA-Z]*\n(.*?)```", markdown, flags=re.DOTALL)


def _readme_radar_invocations() -> list[list[str]]:
    invocations: list[list[str]] = []
    for block in _code_blocks(_readme()):
        for line in block.splitlines():
            match = re.search(r"\buv run radar\s+(.+)$", line)
            if match:
                invocations.append(shlex.split(match.group(1), comments=True))
    return invocations


def test_readme_documents_some_radar_commands() -> None:
    assert len(_readme_radar_invocations()) >= 5


@pytest.mark.parametrize("tokens", _readme_radar_invocations() if README.exists() else [])
def test_readme_radar_commands_exist(tokens: list[str]) -> None:
    consumed, is_leaf = cli_path(tokens)
    assert consumed, f"unknown command in README: radar {' '.join(tokens)}"
    assert is_leaf, f"README command stops at a group: radar {' '.join(tokens)}"


@pytest.mark.parametrize("field", sorted(Settings.model_fields))
def test_every_setting_is_documented(field: str) -> None:
    env_name = f"RADAR_{field.upper()}"
    assert env_name in _readme(), f"{env_name} missing from README configuration table"
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert env_name in env_example, f"{env_name} missing from .env.example"


def _normalise(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def test_readme_graph_diagram_matches_code() -> None:
    readme = _readme()
    start = readme.index("<!-- GRAPH:START -->")
    end = readme.index("<!-- GRAPH:END -->")
    assert _normalise(graph_mermaid()) in _normalise(readme[start:end]), (
        "README graph is stale: run `uv run python scripts/export_graph.py "
        "--out docs/graph.mmd --readme README.md`"
    )


def test_readme_has_required_sections_and_filled_results() -> None:
    readme = _readme()
    for heading in (
        "## Quickstart",
        "## Architecture",
        "## Using with Claude Code",
        "## Configuration",
        "## LLM backends",
        "## Design decisions",
        "## Evaluation",
        "## Testing",
        "## Project layout",
        "## License",
    ):
        assert heading in readme, f"missing section {heading}"
    start = readme.index("<!-- EVAL-RESULTS:START -->") + len("<!-- EVAL-RESULTS:START -->")
    end = readme.index("<!-- EVAL-RESULTS:END -->")
    results = readme[start:end].strip()
    assert results.count("|") >= 6, "eval results table is empty: paste real output"
    assert "<!-- EVAL-FULL:START -->" in readme
    assert "<!-- EVAL-FULL:END -->" in readme


def test_license_is_mit() -> None:
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")


def test_architecture_doc_covers_required_topics() -> None:
    doc = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    for heading in (
        "## Components",
        "## Data model",
        "## Search: tokenizer and BM25",
        "## Life of a question",
        "## Tracing and timing model",
        "## Error handling",
        "## Deployment topology",
    ):
        assert heading in doc, f"missing section {heading}"
    assert "sequenceDiagram" in doc
