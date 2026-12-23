# Research Radar Plan 01: Foundation + Knowledge Base Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Scaffold the `research-radar` Python project and build the self-made knowledge base: a tokenizer, BM25 math, SQLite storage with an inverted index and migrations, filtered search with snippets, run/eval record storage, and an FTS5 reference ranker that our BM25 is checked against.

**Architecture:** A uv/hatchling src-layout package `radar`. `radar.kb` holds pure functions (`tokenizer`, `bm25`, `categories`, `snippet`), a migration runner (`migrate` + `migrations/NNNN_*.sql`), and `KnowledgeBase` (`store.py`), the only class that runs SQL against the radar DB. Search does one SQL fetch of postings, document lengths and filters, then scores in Python. `FTS5Baseline` is an in-memory SQLite FTS5 index that tests and evals use as a reference.

**Tech Stack:** Python >=3.12 (3.13 locally), uv, hatchling, pydantic v2, pydantic-settings, Typer, sqlite3 (stdlib; JSON1 + FTS5, verified available in Python 3.13 on Windows, SQLite 3.50), pytest + pytest-asyncio, ruff, mypy --strict, pre-commit.

**Spec:** `docs/superpowers/specs/2026-12-23-research-radar-design.md` (milestone 1; sections 4, 11, 13 KB parts, 14). **Binding cross-plan contracts:** `docs/superpowers/plans/2026-12-23-00-contracts.md`. Read both before starting.

## Global Constraints

- Python `>=3.12`; package manager `uv`; src layout `src/radar/`; build backend `hatchling`.
- Entry point: `[project.scripts] radar = "radar.cli:app"` (Typer app object named `app`; sub-app `kb_app` registered as `radar kb`).
- `uv run ruff check`, `uv run ruff format --check .`, `uv run mypy --strict src` (tests are not under strict), and `uv run pytest` must all pass at the end of every task.
- pytest config: `asyncio_mode = "auto"`, `testpaths = ["tests"]`; markers `network` and `llm`, both deselected by default through `addopts`.
- No network in tests and no real LLM in tests.
- Logging goes to stderr. Never `print` in library code (CLI output via `typer.echo` only).
- Nothing outside `src/radar/kb/` executes SQL against the radar DB. (Tests may open the DB file read-only to inspect it.)
- All datetimes are timezone-aware UTC, stored as ISO-8601 strings (`datetime.isoformat()`). `KnowledgeBase` normalizes naive datetimes (assumed UTC) and other offsets to UTC on write.
- Paper ids are versionless arXiv ids (`"2401.01234"`, `"cs/0101001"`).
- BM25: `k1 = 1.5`, `b = 0.75`, `IDF = ln(1 + (N - df + 0.5)/(df + 0.5))`, title weight x2.
- Settings: `pydantic-settings`, env prefix `RADAR_`, `.env` file, fields exactly as in the contracts.
- `radar.models` is the contract code verbatim. The only difference is that `ruff format` collapses the two spaces before the `# category -> paper count` comment.
- Schema deviation (intentional, documented later in README): `runs` also has `flagged_citations`, `intent` and `error` columns.
- Layout deviation: the spec lists `kb/schema.sql`. Per the contracts, the schema lives in `kb/migrations/0001_init.sql` instead, and there is no separate `schema.sql`.
- Tests layout: `tests/unit/`, `tests/integration/`, `tests/fixtures/`. Shared fixtures (`tmp_kb`, `make_paper`, `small_corpus`) live in `tests/conftest.py`. pytest runs with `--import-mode=importlib`, so test modules never import from `conftest`. They use fixtures only.
- Work on a feature branch (e.g. `git switch -c plan-01-foundation-kb`). Never commit to `main` directly.

## Review Focus

1. **Re-ingesting papers already in the KB** (daily ingests overlap): counts go to `updated`, and terms, postings, doc_stats and kb_meta stay byte-identical. *Pinned by* `test_reingest_identical_batch_is_idempotent` and `test_duplicate_ids_in_one_batch_last_wins` (Task 6).
2. **Junk queries** (empty, stopword-only, SQL metacharacters like `'; DROP TABLE`, 5,000-word queries): search returns `[]` or normal hits, never raises or corrupts data. *Pinned by* `TestEdgeCases` (Task 7).
3. **Naive or non-UTC datetimes** from an upstream parser: these are stored as UTC, so `since` filtering and earliest/latest stats stay correct. *Pinned by* `test_naive_and_offset_datetimes_are_normalised_to_utc` (Task 6) and `test_since_is_inclusive_of_the_whole_day` (Task 7).
4. **Concurrent use from several threads** (FastAPI threadpool plus run recorder): no `sqlite3.ProgrammingError` and no lost writes. *Pinned by* `test_concurrent_writers_and_readers` (Task 6).
5. **A DB from a newer schema, or a migration that fails halfway**: you get a clear error, and the DB stays at its previous version with no half-created tables. A crash mid-upsert leaves the KB unchanged. *Pinned by* `test_database_newer_than_code_is_rejected` and `test_failing_migration_rolls_back_and_keeps_version` (Task 5), and `test_failed_batch_rolls_back_everything` (Task 6).

---

## File Structure

| File | Responsibility |
|---|---|
| `pyproject.toml` | Project metadata, all runtime deps (contracts), dev group, hatch/ruff/mypy/pytest config |
| `.python-version`, `.gitignore`, `.gitattributes`, `.env.example`, `.pre-commit-config.yaml` | Tooling and repo hygiene |
| `src/radar/__init__.py` | `__version__` |
| `src/radar/__main__.py` | `python -m radar` calls the Typer app |
| `src/radar/cli.py` | Typer `app`, `kb_app` sub-app, `version` command |
| `src/radar/config.py` | `Settings`, `get_settings()` |
| `src/radar/models.py` | Pydantic models (contract code) |
| `src/radar/kb/tokenizer.py` | `tokenize`, `stem`, `STOPWORDS` |
| `src/radar/kb/bm25.py` | `K1`, `B`, `idf`, `term_score` |
| `src/radar/kb/categories.py` | `CATEGORY_RE`, `is_valid_category` |
| `src/radar/kb/migrate.py` | `Migration`, `load_migrations`, `current_version`, `apply_migrations` |
| `src/radar/kb/migrations/0001_init.sql` | Full schema (spec section 4.1 plus deviation columns) |
| `src/radar/kb/snippet.py` | `make_snippet` |
| `src/radar/kb/store.py` | `KnowledgeBase` |
| `src/radar/kb/fts_baseline.py` | `FTS5Baseline` |
| `tests/conftest.py` | `make_paper`, `tmp_kb`, `small_corpus` fixtures |
| `tests/fixtures/papers_small.jsonl` | 20 synthetic papers |
| `tests/unit/test_*.py`, `tests/integration/test_bm25_vs_fts5.py` | Tests |

---

### Task 1: Project scaffold, tooling, and minimal CLI

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `.gitattributes`, `.env.example`, `.pre-commit-config.yaml`
- Create: `src/radar/__init__.py`, `src/radar/__main__.py`, `src/radar/cli.py`
- Create: `tests/integration/.gitkeep`, `tests/fixtures/.gitkeep`
- Test: `tests/unit/test_cli.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `radar.__version__: str = "0.1.0"`; `radar.cli.app: typer.Typer`; `radar.cli.kb_app: typer.Typer` (mounted as `radar kb`; plan 02 adds `kb stats` to it); command `radar version`, which prints `radar 0.1.0`. Later plans append commands to `cli.py` in their own `# --- plan NN: ... ---` sections.

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "research-radar"
version = "0.1.0"
description = "arXiv research assistant: own BM25 knowledge base, own MCP server, LangGraph workflow, evals."
requires-python = ">=3.12"
dependencies = [
    "pydantic>=2.7",
    "pydantic-settings>=2.3",
    "typer>=0.12",
    "rich>=13",
    "httpx>=0.27",
    "feedparser>=6.0",
    "mcp>=1.9",
    "langchain-core>=0.3",
    "langchain>=0.3",
    "langgraph>=0.4",
    "langgraph-checkpoint-sqlite>=2.0",
    "langchain-mcp-adapters>=0.1",
    "langchain-anthropic>=0.3",
    "langchain-openai>=0.3",
    "langchain-ollama>=0.3",
    "langsmith>=0.3",
    "fastapi>=0.115",
    "uvicorn[standard]>=0.30",
    "jinja2>=3.1",
    "sse-starlette>=2.1",
    "pyyaml>=6",
    "aiosqlite>=0.20",
]

[project.scripts]
radar = "radar.cli:app"

[dependency-groups]
dev = [
    "pytest>=8",
    "pytest-asyncio>=0.24",
    "ruff>=0.6",
    "mypy>=1.11",
    "pre-commit>=3.8",
    "types-pyyaml",
    "respx>=0.21",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/radar"]

[tool.ruff]
line-length = 100
target-version = "py312"
src = ["src", "tests"]

[tool.ruff.lint]
select = ["E", "F", "W", "I", "UP", "B", "SIM", "RUF"]

[tool.mypy]
python_version = "3.12"
strict = true
mypy_path = "src"
plugins = ["pydantic.mypy"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
asyncio_default_fixture_loop_scope = "function"
addopts = ["--import-mode=importlib", "-m", "not network and not llm"]
markers = [
    "network: test performs real network I/O (deselected by default)",
    "llm: test calls a real LLM (deselected by default)",
]
```

- [ ] **Step 2: Write the repo hygiene files**

`.python-version`:

```text
3.13
```

`.gitignore`:

```gitignore
# Python / tooling
__pycache__/
*.py[cod]
.venv/
.mypy_cache/
.ruff_cache/
.pytest_cache/
.coverage
htmlcov/
dist/
build/
*.egg-info/

# Local configuration and secrets
.env

# Runtime data (radar.db, checkpoints.db, eval.db and their WAL/SHM files)
data/
*.db
*.db-wal
*.db-shm

# Eval reports: Markdown summaries are committed, raw JSON dumps are not
reports/*.json

# Editors / OS
.idea/
.vscode/
.DS_Store
Thumbs.db
```

`.gitattributes` (keeps LF endings in the repo even with Windows `core.autocrlf`, so fixtures and CI behave the same everywhere):

```gitattributes
* text=auto eol=lf
```

`.env.example`:

```dotenv
# Research Radar configuration. Copy to .env and adjust; every RADAR_* variable is optional.
RADAR_MODEL=claude-code:sonnet
RADAR_JUDGE_MODEL=claude-code:sonnet
RADAR_DB_PATH=data/radar.db
RADAR_CHECKPOINT_PATH=data/checkpoints.db
RADAR_MCP_TRANSPORT=stdio
RADAR_MCP_URL=http://127.0.0.1:8765/mcp
RADAR_MAX_ATTEMPTS=2
RADAR_TOP_K=5
RADAR_LOG_LEVEL=INFO

# Provider credentials: only needed for the provider named in RADAR_MODEL / RADAR_JUDGE_MODEL.
# ANTHROPIC_API_KEY=
# OPENAI_API_KEY=
# OLLAMA_HOST=http://127.0.0.1:11434

# Optional LangSmith tracing.
# LANGSMITH_TRACING=true
# LANGSMITH_API_KEY=
# LANGSMITH_PROJECT=research-radar
```

`.pre-commit-config.yaml` (ruff and mypy run through `uv run`, so the hook versions always match the lockfile):

```yaml
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v5.0.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
      - id: check-toml
      - id: check-added-large-files
        args: ["--maxkb=2048"]
  - repo: local
    hooks:
      - id: ruff-check
        name: ruff check
        entry: uv run ruff check --fix
        language: system
        types: [python]
      - id: ruff-format
        name: ruff format
        entry: uv run ruff format
        language: system
        types: [python]
      - id: mypy
        name: mypy --strict src
        entry: uv run mypy --strict src
        language: system
        types: [python]
        pass_filenames: false
```

- [ ] **Step 3: Create the package root and sync**

`src/radar/__init__.py`:

```python
"""Research Radar: arXiv knowledge base + MCP server + LangGraph workflow."""

__version__ = "0.1.0"
```

Create the empty placeholder files `tests/integration/.gitkeep` and `tests/fixtures/.gitkeep`.

Run: `uv sync`
Expected: creates `.venv/` and `uv.lock` and installs all runtime and dev dependencies, ending with no errors. (hatchling needs `src/radar/` to exist, which is why `__init__.py` comes first.)

- [ ] **Step 4: Write the failing CLI test**

`tests/unit/test_cli.py`:

```python
from typer.testing import CliRunner

from radar import __version__
from radar.cli import app

runner = CliRunner()


def test_version_command_prints_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"radar {__version__}"


def test_kb_subcommand_group_is_registered() -> None:
    result = runner.invoke(app, ["kb", "--help"])
    assert result.exit_code == 0
    assert "Inspect the knowledge base" in result.stdout


def test_no_args_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "version" in result.stdout
```

- [ ] **Step 5: Run it to verify it fails**

Run: `uv run pytest tests/unit/test_cli.py -v`
Expected: FAIL (collection error) with `ModuleNotFoundError: No module named 'radar.cli'`

- [ ] **Step 6: Implement the CLI and `__main__`**

`src/radar/cli.py` (`kb_app` gets an explicit callback so Typer treats it as a command group even before plan 02 adds `kb stats`):

```python
"""Typer CLI entry point (`radar`). Later plans append commands in delimited sections."""

from __future__ import annotations

import typer

from radar import __version__

app = typer.Typer(
    name="radar",
    help="Research Radar: arXiv knowledge base, MCP server and LangGraph assistant.",
    no_args_is_help=True,
    add_completion=False,
)

kb_app = typer.Typer(help="Inspect the knowledge base.", no_args_is_help=True)
app.add_typer(kb_app, name="kb")


@kb_app.callback()
def kb_callback() -> None:
    """Knowledge base commands."""


# --- plan 01: core commands -------------------------------------------------


@app.command()
def version() -> None:
    """Print the installed Research Radar version."""
    typer.echo(f"radar {__version__}")
```

`src/radar/__main__.py`:

```python
from radar.cli import app

app()
```

- [ ] **Step 7: Run tests and smoke-test the entry points**

Run: `uv run pytest tests/unit/test_cli.py -v`
Expected: 3 passed

Run: `uv run radar version` and then `uv run python -m radar version`
Expected: both print `radar 0.1.0`

- [ ] **Step 8: Run the full quality gate and pre-commit**

Run: `uv run ruff check; uv run ruff format --check .; uv run mypy --strict src; uv run pytest`
Expected: `All checks passed!`, `... files already formatted`, `Success: no issues found in 3 source files`, `3 passed`

Run: `uv run pre-commit install` and then `git add -A` and `uv run pre-commit run --all-files`
Expected: every hook `Passed` (the first run downloads `pre-commit-hooks`). If `end-of-file-fixer` or `trailing-whitespace` modifies a file, re-run until all pass.

- [ ] **Step 9: Commit**

```bash
git add pyproject.toml uv.lock .python-version .gitignore .gitattributes .env.example .pre-commit-config.yaml src/radar tests
git commit -m "chore: scaffold research-radar package, tooling and minimal CLI"
```

---

### Task 2: Settings and domain models

**Files:**
- Create: `src/radar/config.py`, `src/radar/models.py`
- Test: `tests/unit/test_config.py`, `tests/unit/test_models.py`

**Interfaces:**
- Consumes: `.env.example` (Task 1).
- Produces (exact contract names): `radar.config.Settings` (fields `model`, `judge_model`, `db_path: Path`, `checkpoint_path: Path`, `mcp_transport: Literal["stdio","http"]`, `mcp_url`, `max_attempts`, `top_k`, `log_level`); `radar.config.get_settings() -> Settings` (not cached); `radar.models.{Intent, Variant, Paper, Hit, UpsertResult, IngestResult, KBStats, Filters, NodeTiming, RunRecord, EvalResult}`.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_config.py`:

```python
from pathlib import Path

import pytest

from radar.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Run from an empty dir so a developer's real .env never leaks into tests.
    monkeypatch.chdir(tmp_path)
    for var in [
        "RADAR_MODEL",
        "RADAR_JUDGE_MODEL",
        "RADAR_DB_PATH",
        "RADAR_CHECKPOINT_PATH",
        "RADAR_MCP_TRANSPORT",
        "RADAR_MCP_URL",
        "RADAR_MAX_ATTEMPTS",
        "RADAR_TOP_K",
        "RADAR_LOG_LEVEL",
    ]:
        monkeypatch.delenv(var, raising=False)


def test_defaults() -> None:
    s = get_settings()
    assert s.model == "claude-code:sonnet"
    assert s.judge_model == "claude-code:sonnet"
    assert s.db_path == Path("data/radar.db")
    assert s.checkpoint_path == Path("data/checkpoints.db")
    assert s.mcp_transport == "stdio"
    assert s.mcp_url == "http://127.0.0.1:8765/mcp"
    assert s.max_attempts == 2
    assert s.top_k == 5
    assert s.log_level == "INFO"


def test_env_vars_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RADAR_MODEL", "ollama:llama3.1")
    monkeypatch.setenv("RADAR_DB_PATH", "x/y.db")
    monkeypatch.setenv("RADAR_TOP_K", "9")
    monkeypatch.setenv("RADAR_MCP_TRANSPORT", "http")
    s = get_settings()
    assert s.model == "ollama:llama3.1"
    assert s.db_path == Path("x/y.db")
    assert s.top_k == 9
    assert s.mcp_transport == "http"


def test_dotenv_file_is_read(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("RADAR_MAX_ATTEMPTS=4\nUNRELATED=1\n", encoding="utf-8")
    assert get_settings().max_attempts == 4


def test_invalid_transport_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RADAR_MCP_TRANSPORT", "carrier-pigeon")
    with pytest.raises(ValueError):
        Settings()


def test_get_settings_is_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    first = get_settings()
    monkeypatch.setenv("RADAR_TOP_K", "11")
    assert get_settings().top_k == 11
    assert first.top_k == 5


def test_env_example_lists_exactly_the_settings_fields() -> None:
    example = Path(__file__).resolve().parents[2] / ".env.example"
    keys = {
        line.split("=", 1)[0].removeprefix("RADAR_").lower()
        for line in example.read_text(encoding="utf-8").splitlines()
        if line.startswith("RADAR_")
    }
    assert keys == set(Settings.model_fields)
```

`tests/unit/test_models.py`:

```python
from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from radar.models import Filters, KBStats, NodeTiming, Paper, RunRecord, UpsertResult


def test_paper_defaults_and_json_roundtrip() -> None:
    p = Paper(
        id="2401.01234",
        title="T",
        abstract="A",
        published=datetime(2024, 1, 2, tzinfo=UTC),
        updated=datetime(2024, 1, 3, tzinfo=UTC),
    )
    assert p.authors == [] and p.categories == []
    assert p.pdf_url is None and p.ingested_at is None
    assert Paper.model_validate_json(p.model_dump_json()) == p


def test_run_record_rejects_unknown_variant() -> None:
    with pytest.raises(ValidationError):
        RunRecord.model_validate(
            {
                "run_id": "r",
                "thread_id": "t",
                "variant": "bogus",
                "question": "q",
                "answer": "a",
                "model": "m",
                "created_at": datetime(2024, 1, 1, tzinfo=UTC),
                "total_ms": 1.0,
            }
        )


def test_run_record_defaults_and_nested_timings() -> None:
    r = RunRecord(
        run_id="r",
        thread_id="t",
        variant="graph",
        question="q",
        answer="a",
        model="m",
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
        total_ms=12.5,
        node_timings=[
            NodeTiming(node="route", started_at=datetime(2024, 1, 1, tzinfo=UTC), duration_ms=3.0)
        ],
    )
    assert r.llm_ms == 0.0 and r.tokens_in == 0 and r.error is None and r.intent is None
    dumped = r.model_dump(mode="json")
    assert dumped["node_timings"][0]["node"] == "route"
    assert RunRecord.model_validate(dumped) == r


def test_small_models() -> None:
    assert UpsertResult() == UpsertResult(inserted=0, updated=0)
    assert Filters(since=date(2024, 5, 1)).categories is None
    s = KBStats(
        doc_count=0,
        avg_doc_len=0.0,
        categories={},
        earliest_published=None,
        latest_published=None,
        last_ingest=None,
    )
    assert s.doc_count == 0
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/unit/test_config.py tests/unit/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'radar.config'` (and `'radar.models'`)

- [ ] **Step 3: Implement `config.py`**

`src/radar/config.py`:

```python
"""Application settings loaded from environment variables (prefix ``RADAR_``) and ``.env``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RADAR_", env_file=".env", extra="ignore")

    model: str = "claude-code:sonnet"
    judge_model: str = "claude-code:sonnet"
    db_path: Path = Path("data/radar.db")
    checkpoint_path: Path = Path("data/checkpoints.db")
    mcp_transport: Literal["stdio", "http"] = "stdio"
    mcp_url: str = "http://127.0.0.1:8765/mcp"
    max_attempts: int = 2
    top_k: int = 5
    log_level: str = "INFO"


def get_settings() -> Settings:
    """Build a fresh Settings object (deliberately not cached; construction is cheap)."""
    return Settings()
```

- [ ] **Step 4: Implement `models.py` (contract code, ruff-formatted)**

`src/radar/models.py`:

```python
from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal["search", "lookup", "stats", "out_of_scope"]
Variant = Literal["graph", "react"]


class Paper(BaseModel):
    id: str
    title: str
    abstract: str
    authors: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    published: datetime
    updated: datetime
    pdf_url: str | None = None
    ingested_at: datetime | None = None


class Hit(BaseModel):
    id: str
    title: str
    snippet: str
    score: float
    published: datetime


class UpsertResult(BaseModel):
    inserted: int = 0
    updated: int = 0


class IngestResult(BaseModel):
    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    errors: list[str] = Field(default_factory=list)


class KBStats(BaseModel):
    doc_count: int
    avg_doc_len: float
    categories: dict[str, int]  # category -> paper count
    earliest_published: datetime | None
    latest_published: datetime | None
    last_ingest: datetime | None


class Filters(BaseModel):
    categories: list[str] | None = None
    since: date | None = None
    paper_id: str | None = None


class NodeTiming(BaseModel):
    node: str
    started_at: datetime
    duration_ms: float


class RunRecord(BaseModel):
    run_id: str
    thread_id: str
    variant: Variant
    question: str
    answer: str
    retrieved_ids: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    flagged_citations: list[str] = Field(default_factory=list)
    intent: Intent | None = None
    model: str
    created_at: datetime
    total_ms: float
    llm_ms: float = 0.0
    tool_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    error: str | None = None
    node_timings: list[NodeTiming] = Field(default_factory=list)


class EvalResult(BaseModel):
    eval_id: str
    run_id: str
    question_id: str
    metric: str
    score: float
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_config.py tests/unit/test_models.py -v`
Expected: 10 passed

- [ ] **Step 6: Quality gate**

Run: `uv run ruff check; uv run ruff format --check .; uv run mypy --strict src; uv run pytest`
Expected: all clean; 13 passed

- [ ] **Step 7: Commit**

```bash
git add src/radar/config.py src/radar/models.py tests/unit/test_config.py tests/unit/test_models.py
git commit -m "feat: add RADAR_ settings and pydantic domain models"
```

---

### Task 3: Tokenizer

**Files:**
- Create: `src/radar/kb/__init__.py`, `src/radar/kb/tokenizer.py`
- Test: `tests/unit/test_tokenizer.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `radar.kb.tokenizer.tokenize(text: str) -> list[str]` (order and duplicates preserved), `stem(token: str) -> str`, `STOPWORDS: frozenset[str]`. Used by `store.py` (index and query), `snippet.py`, and `fts_baseline.py` (`STOPWORDS`).

Tokenizer rules (spec section 4.2):
1. NFKC normalize, then lowercase.
2. Candidates are Unicode alphanumeric runs joined by single `-` or `.` characters (regex `[^\W_]+(?:[-.][^\W_]+)*`). A trailing `.`/`-` is never part of a token.
3. A candidate containing a digit is kept whole (`gpt-4`, `llama-3`, `gpt-3.5`, `3.5`). Otherwise it is split on `-`/`.` (`self-attention` becomes `self`, `attention`).
4. Drop stopwords and single non-digit characters.
5. Apply the light suffix stemmer to tokens without digits. Step 1 handles plurals: `sses`→`ss`, `ies`→`y`, `ches/shes/xes/zes`→drop `es`, and a final `s` is dropped unless the word ends in `ss/us/is`. Step 2 strips one of `ied`→`y`, `-ing`/`-ed` (only if the remaining base has 3 or more characters and a vowel; a doubled final consonant in `bdgmnprt` is undoubled when the base has 4 or more characters), or `-ly` (when 4 or more characters remain). Tokens of length 3 or less are unchanged.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_tokenizer.py`:

```python
import pytest

from radar.kb.tokenizer import STOPWORDS, stem, tokenize


class TestStem:
    @pytest.mark.parametrize(
        ("word", "expected"),
        [
            ("models", "model"),
            ("transformers", "transformer"),
            ("studies", "study"),
            ("classes", "class"),
            ("approaches", "approach"),
            ("boxes", "box"),
            ("images", "image"),
            ("learning", "learn"),
            ("training", "train"),
            ("trained", "train"),
            ("embedding", "embed"),
            ("embeddings", "embed"),
            ("embedded", "embed"),
            ("running", "run"),
            ("efficiently", "efficient"),
            ("applied", "apply"),
        ],
    )
    def test_suffixes(self, word: str, expected: str) -> None:
        assert stem(word) == expected

    @pytest.mark.parametrize(
        "word",
        ["class", "corpus", "analysis", "attention", "string", "using", "used", "bert", "gpt-4"],
    )
    def test_words_left_alone(self, word: str) -> None:
        assert stem(word) == word

    def test_short_tokens_unchanged(self) -> None:
        assert stem("is") == "is"
        assert stem("ids") == "ids"

    def test_tokens_with_digits_never_stemmed(self) -> None:
        assert stem("llama-3s") == "llama-3s"
        assert stem("100ms") == "100ms"

    def test_idempotent_on_stemmed_terms(self) -> None:
        for w in ["model", "learn", "train", "embed", "study", "class", "efficient"]:
            assert stem(stem(w)) == stem(w)


class TestTokenize:
    def test_lowercases_and_drops_stopwords(self) -> None:
        assert tokenize("The Transformer is all you need") == ["transformer", "need"]

    def test_keeps_hyphenated_terms_with_digits(self) -> None:
        assert tokenize("GPT-4 beats LLaMA-3 and gpt-3.5") == [
            "gpt-4",
            "beat",
            "llama-3",
            "gpt-3.5",
        ]

    def test_splits_hyphenated_words_without_digits(self) -> None:
        assert tokenize("self-attention state-of-the-art") == ["self", "attention", "state", "art"]

    def test_numbers_kept(self) -> None:
        assert tokenize("trained on 128 GPUs for 3.5 days in 2024") == [
            "train",
            "128",
            "gpus",  # "-us" endings are protected (corpus, status), a known light-stemmer quirk
            "3.5",
            "day",
            "2024",
        ]

    def test_sentence_punctuation_is_not_part_of_token(self) -> None:
        assert tokenize("We use BERT. Results improve, e.g. accuracy!") == [
            "use",
            "bert",
            "result",
            "improve",
            "accuracy",
        ]

    def test_nfkc_normalizes_compatibility_characters(self) -> None:
        # Fullwidth "GPT-4" (U+FF27 U+FF30 U+FF34 - U+FF14) and the "fi" ligature (U+FB01).
        fullwidth = "".join(chr(c) for c in (0xFF27, 0xFF30, 0xFF34)) + "-" + chr(0xFF14)
        assert tokenize(f"{fullwidth} {chr(0xFB01)}ne-tuning") == ["gpt-4", "fine", "tun"]

    def test_unicode_letters_survive(self) -> None:
        assert tokenize("Café réseau") == ["café", "réseau"]

    def test_underscores_and_symbols_split(self) -> None:
        assert tokenize("snake_case foo/bar x+y") == ["snake", "case", "foo", "bar"]

    def test_single_letters_dropped_but_single_digits_kept(self) -> None:
        assert tokenize("a b c 7") == ["7"]

    def test_empty_whitespace_and_only_stopwords(self) -> None:
        assert tokenize("") == []
        assert tokenize("   \n\t ") == []
        assert tokenize("the of and") == []

    def test_duplicates_and_order_preserved(self) -> None:
        assert tokenize("graph graph neural graph") == ["graph", "graph", "neural", "graph"]

    def test_query_terms_match_document_terms(self) -> None:
        doc = "Fine-tuning LLaMA-3 models with retrieval-augmented generation"
        assert set(tokenize("llama-3 model retrieval")) <= set(tokenize(doc))


def test_stopwords_are_lowercase_and_nonempty() -> None:
    assert len(STOPWORDS) > 100
    assert all(w == w.lower() for w in STOPWORDS)
    assert "the" in STOPWORDS and "transformer" not in STOPWORDS
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/unit/test_tokenizer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'radar.kb'`

- [ ] **Step 3: Implement**

`src/radar/kb/__init__.py`:

```python
"""Knowledge base: SQLite storage, own tokenizer, own inverted index and BM25 ranking."""
```

`src/radar/kb/tokenizer.py`:

```python
"""Tokenizer shared by indexing and querying.

Pipeline: NFKC normalize -> lowercase -> extract alphanumeric runs (internal ``-``/``.`` allowed)
-> compounds that contain a digit are kept whole (``gpt-4``, ``llama-3``, ``gpt-3.5``, ``1.5``),
other compounds are split on ``-``/``.`` (``self-attention`` -> ``self``, ``attention``)
-> drop stopwords and single letters -> light suffix stemming (words without digits only).
"""

from __future__ import annotations

import re
import unicodedata

# Unicode alphanumeric runs, optionally joined by single '-' or '.' characters.
_CANDIDATE_RE = re.compile(r"[^\W_]+(?:[-.][^\W_]+)*")
_SPLIT_RE = re.compile(r"[-.]")
_VOWELS = frozenset("aeiouy")
# Doubled final consonants that are undoubled after removing -ing/-ed ("running" -> "run").
_UNDOUBLE = frozenset("bdgmnprt")

_STOPWORD_TEXT = """
    a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    few for from further had has have having he her here hers herself him himself his how
    i if in into is it its itself just me more most my myself no nor not of off on once
    only or other our ours ourselves out over own same she should so some such than that
    the their theirs them themselves then there these they this those through to too under
    until up very via was we were what when where which while who whom why will with would
    you your yours yourself yourselves
"""
STOPWORDS: frozenset[str] = frozenset(_STOPWORD_TEXT.split())


def _has_vowel(s: str) -> bool:
    return any(ch in _VOWELS for ch in s)


def stem(token: str) -> str:
    """Light, deterministic suffix stemmer (plural, -ing, -ed, -ly).

    Tokens of length <= 3 and tokens containing digits are returned unchanged.
    """
    if len(token) <= 3 or any(ch.isdigit() for ch in token):
        return token
    t = token
    # Step 1: plurals.
    if t.endswith("sses"):
        t = t[:-2]  # classes -> class
    elif t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"  # studies -> study
    elif t.endswith(("ches", "shes", "xes", "zes")):
        t = t[:-2]  # approaches -> approach, boxes -> box
    elif t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]  # models -> model (but not class / corpus / analysis)
    # Step 2: at most one verbal/adverbial suffix.
    if t.endswith("ied") and len(t) > 4:
        return t[:-3] + "y"  # applied -> apply
    for suffix in ("ing", "ed"):
        if t.endswith(suffix):
            base = t[: -len(suffix)]
            if len(base) >= 3 and _has_vowel(base):
                if len(base) >= 4 and base[-1] == base[-2] and base[-1] in _UNDOUBLE:
                    base = base[:-1]  # embedd -> embed, runn -> run
                t = base
            break
    else:
        if t.endswith("ly") and len(t) - 2 >= 4:
            t = t[:-2]  # efficiently -> efficient
    return t


def _expand(candidate: str) -> list[str]:
    if any(ch.isdigit() for ch in candidate):
        return [candidate]
    return [part for part in _SPLIT_RE.split(candidate) if part]


def tokenize(text: str) -> list[str]:
    """Turn text into index terms (order and duplicates preserved, so callers can count tf)."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    out: list[str] = []
    for match in _CANDIDATE_RE.finditer(normalized):
        for raw in _expand(match.group()):
            if raw in STOPWORDS:
                continue
            if len(raw) == 1 and not raw.isdigit():
                continue
            out.append(stem(raw))
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_tokenizer.py -v`
Expected: 41 passed

- [ ] **Step 5: Quality gate**

Run: `uv run ruff check; uv run ruff format --check .; uv run mypy --strict src; uv run pytest`
Expected: all clean; 54 passed

- [ ] **Step 6: Commit**

```bash
git add src/radar/kb/__init__.py src/radar/kb/tokenizer.py tests/unit/test_tokenizer.py
git commit -m "feat(kb): add NFKC tokenizer with stopwords and light suffix stemmer"
```

---

### Task 4: BM25 math

**Files:**
- Create: `src/radar/kb/bm25.py`
- Test: `tests/unit/test_bm25.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `K1 = 1.5`, `B = 0.75`, `idf(n_docs: int, df: int) -> float`, `term_score(tf: int, doc_len: int, avg_doc_len: float, idf_value: float, k1: float = K1, b: float = B) -> float`. `idf` raises `ValueError` on negative input. `term_score` returns `0.0` for `tf <= 0` and treats `avg_doc_len <= 0` as length ratio 1.

- [ ] **Step 1: Write the failing tests (hand-computed values in the comments)**

`tests/unit/test_bm25.py`:

```python
import itertools
import math

import pytest

from radar.kb.bm25 import K1, B, idf, term_score


def test_constants() -> None:
    assert K1 == 1.5
    assert B == 0.75


class TestIdf:
    def test_hand_computed_rare_term(self) -> None:
        # N=10, df=1: ln(1 + 9.5/1.5) = ln(7.333...) = 1.992430
        assert idf(10, 1) == pytest.approx(1.992430, abs=1e-6)

    def test_hand_computed_half_the_corpus(self) -> None:
        # N=10, df=5: ln(1 + 5.5/5.5) = ln 2
        assert idf(10, 5) == pytest.approx(math.log(2))

    def test_term_in_every_doc_is_small_but_positive(self) -> None:
        # N=10, df=10: ln(1 + 0.5/10.5) = 0.046520
        assert idf(10, 10) == pytest.approx(0.046520, abs=1e-6)
        assert idf(10, 10) > 0

    def test_monotonically_decreasing_in_df(self) -> None:
        values = [idf(100, df) for df in range(1, 101)]
        assert all(a > b for a, b in itertools.pairwise(values))

    def test_negative_inputs_rejected(self) -> None:
        with pytest.raises(ValueError):
            idf(-1, 0)
        with pytest.raises(ValueError):
            idf(10, -1)


class TestTermScore:
    def test_average_length_doc_with_tf1_equals_idf(self) -> None:
        # tf=1, dl=avgdl: 1*2.5 / (1 + 1.5*1) = 1.0
        assert term_score(1, 10, 10.0, 2.0) == pytest.approx(2.0)

    def test_hand_computed_long_doc(self) -> None:
        # tf=2, dl=10, avgdl=5: denom = 2 + 1.5*(0.25 + 0.75*2) = 4.625; 2*2.5/4.625 = 1.081081
        assert term_score(2, 10, 5.0, 1.0) == pytest.approx(1.081081, abs=1e-6)

    def test_hand_computed_short_doc(self) -> None:
        # tf=3, dl=4, avgdl=8: denom = 3 + 1.5*(0.25 + 0.375) = 3.9375; 3*2.5/3.9375 = 1.904762
        assert term_score(3, 4, 8.0, 1.0) == pytest.approx(1.904762, abs=1e-6)

    def test_tf_saturates_at_k1_plus_1(self) -> None:
        assert term_score(10_000, 10, 10.0, 1.0) < K1 + 1
        assert term_score(10_000, 10, 10.0, 1.0) == pytest.approx(K1 + 1, rel=1e-3)

    def test_zero_tf_scores_zero(self) -> None:
        assert term_score(0, 10, 10.0, 3.0) == 0.0

    def test_empty_index_average_length_does_not_divide_by_zero(self) -> None:
        assert term_score(1, 5, 0.0, 1.0) == pytest.approx(1.0)

    def test_b_zero_disables_length_normalisation(self) -> None:
        assert term_score(2, 100, 10.0, 1.0, b=0.0) == term_score(2, 1, 10.0, 1.0, b=0.0)

    def test_shorter_doc_scores_higher_for_same_tf(self) -> None:
        assert term_score(1, 5, 10.0, 1.0) > term_score(1, 20, 10.0, 1.0)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/unit/test_bm25.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'radar.kb.bm25'`

- [ ] **Step 3: Implement**

`src/radar/kb/bm25.py`:

```python
"""Okapi BM25 scoring primitives (pure functions, no I/O)."""

from __future__ import annotations

import math

K1 = 1.5
B = 0.75


def idf(n_docs: int, df: int) -> float:
    """BM25 IDF with the +1 inside the log so it is always >= 0.

    ``idf = ln(1 + (N - df + 0.5) / (df + 0.5))``
    """
    if n_docs < 0 or df < 0:
        raise ValueError("n_docs and df must be non-negative")
    return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def term_score(
    tf: int,
    doc_len: int,
    avg_doc_len: float,
    idf_value: float,
    k1: float = K1,
    b: float = B,
) -> float:
    """Contribution of one query term to one document's BM25 score.

    ``idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))``.
    ``avg_doc_len <= 0`` (empty index) is treated as "document has average length".
    """
    if tf <= 0:
        return 0.0
    length_ratio = doc_len / avg_doc_len if avg_doc_len > 0 else 1.0
    norm = k1 * (1.0 - b + b * length_ratio)
    return idf_value * (tf * (k1 + 1.0)) / (tf + norm)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_bm25.py -v`
Expected: 14 passed

- [ ] **Step 5: Quality gate**

Run: `uv run ruff check; uv run ruff format --check .; uv run mypy --strict src; uv run pytest`
Expected: all clean; 68 passed

- [ ] **Step 6: Commit**

```bash
git add src/radar/kb/bm25.py tests/unit/test_bm25.py
git commit -m "feat(kb): add BM25 idf and term score functions"
```

---

### Task 5: Category validation and SQL migrations

**Files:**
- Create: `src/radar/kb/categories.py`, `src/radar/kb/migrate.py`, `src/radar/kb/migrations/0001_init.sql`
- Test: `tests/unit/test_categories.py`, `tests/unit/test_migrate.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `CATEGORY_RE = re.compile(r"^[a-z-]+(\.[A-Za-z-]+)?$")`, `is_valid_category(c: str) -> bool` (also used by plan 03's MCP validation). From `radar.kb.migrate`: `Migration(version: int, name: str, sql: str)` (frozen dataclass), `load_migrations() -> list[Migration]`, `current_version(conn) -> int`, and `apply_migrations(conn: sqlite3.Connection, migrations: Sequence[Migration] | None = None) -> int`. The last one requires an autocommit connection (`isolation_level=None`), runs each migration and its `kb_meta.schema_version` bump in one transaction, raises `RuntimeError` if the DB version is newer than the code, and re-raises `sqlite3.Error` after a rollback. Future plans add schema changes as `0002_<name>.sql` and never edit `0001`.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_categories.py`:

```python
import pytest

from radar.kb.categories import CATEGORY_RE, is_valid_category


@pytest.mark.parametrize("cat", ["cs.AI", "cs.CL", "math", "hep-th", "q-bio.NC", "stat.ML"])
def test_valid(cat: str) -> None:
    assert is_valid_category(cat)


@pytest.mark.parametrize(
    "cat",
    ["", "CS.AI", "cs.", ".AI", "cs.AI.x", "cs AI", "cs.AI'; DROP TABLE papers;--", "cs.AI\n"],
)
def test_invalid(cat: str) -> None:
    assert not is_valid_category(cat)


def test_regex_is_the_contract_pattern() -> None:
    assert CATEGORY_RE.pattern == r"^[a-z-]+(\.[A-Za-z-]+)?$"
```

`tests/unit/test_migrate.py`:

```python
import sqlite3
from collections.abc import Iterator

import pytest

from radar.kb.migrate import Migration, apply_migrations, current_version, load_migrations


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    c = sqlite3.connect(":memory:", isolation_level=None)
    yield c
    c.close()


def _tables(c: sqlite3.Connection) -> set[str]:
    rows = c.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {r[0] for r in rows}


def _columns(c: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in c.execute(f"PRAGMA table_info({table})").fetchall()}


def test_packaged_migrations_are_discovered() -> None:
    migrations = load_migrations()
    assert [m.version for m in migrations][:1] == [1]
    assert migrations[0].name == "init"
    assert "CREATE TABLE" in migrations[0].sql


def test_fresh_database_gets_full_schema(conn: sqlite3.Connection) -> None:
    assert current_version(conn) == 0
    assert apply_migrations(conn) == 1
    assert current_version(conn) == 1
    assert {
        "papers",
        "terms",
        "postings",
        "doc_stats",
        "kb_meta",
        "runs",
        "node_timings",
        "eval_results",
    } <= _tables(conn)


def test_runs_table_has_contract_deviation_columns(conn: sqlite3.Connection) -> None:
    apply_migrations(conn)
    assert {"flagged_citations", "intent", "error"} <= _columns(conn, "runs")


def test_reapplying_is_a_noop(conn: sqlite3.Connection) -> None:
    apply_migrations(conn)
    conn.execute("INSERT INTO kb_meta(key, value) VALUES ('marker', 'x')")
    assert apply_migrations(conn) == 1
    assert conn.execute("SELECT value FROM kb_meta WHERE key = 'marker'").fetchone() == ("x",)


def test_new_migration_applied_on_top(conn: sqlite3.Connection) -> None:
    base = load_migrations()
    extra = Migration(version=2, name="add_t", sql="CREATE TABLE t (x INTEGER);")
    apply_migrations(conn, base)
    assert apply_migrations(conn, [*base, extra]) == 2
    assert "t" in _tables(conn)


def test_failing_migration_rolls_back_and_keeps_version(conn: sqlite3.Connection) -> None:
    base = load_migrations()
    apply_migrations(conn, base)
    broken = Migration(version=2, name="broken", sql="CREATE TABLE half (x INTEGER); NOT SQL;")
    with pytest.raises(sqlite3.Error):
        apply_migrations(conn, [*base, broken])
    assert current_version(conn) == 1
    assert "half" not in _tables(conn)
    assert not conn.in_transaction


def test_database_newer_than_code_is_rejected(conn: sqlite3.Connection) -> None:
    apply_migrations(conn)
    conn.execute("UPDATE kb_meta SET value = '99' WHERE key = 'schema_version'")
    with pytest.raises(RuntimeError, match="newer"):
        apply_migrations(conn)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/unit/test_categories.py tests/unit/test_migrate.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'radar.kb.categories'` / `'radar.kb.migrate'`

- [ ] **Step 3: Implement categories**

`src/radar/kb/categories.py`:

```python
"""arXiv category syntax validation (e.g. ``cs.AI``, ``math``, ``hep-th``, ``q-bio.NC``)."""

from __future__ import annotations

import re

CATEGORY_RE = re.compile(r"^[a-z-]+(\.[A-Za-z-]+)?$")


def is_valid_category(c: str) -> bool:
    """True if ``c`` looks like an arXiv category: lowercase archive, optional ``.Subject``."""
    return bool(CATEGORY_RE.fullmatch(c))
```

- [ ] **Step 4: Write the initial schema migration**

`src/radar/kb/migrations/0001_init.sql` (no `__init__.py` in `migrations/`; it is package data read via `importlib.resources`):

```sql
-- 0001_init: papers, inverted index, KB metadata, run tracing, eval results.
-- Deviation from spec section 4.1 (intentional): runs has extra flagged_citations, intent, error.

CREATE TABLE IF NOT EXISTS kb_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS papers (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    abstract    TEXT NOT NULL,
    authors     TEXT NOT NULL DEFAULT '[]',   -- JSON array of strings
    categories  TEXT NOT NULL DEFAULT '[]',   -- JSON array of strings
    published   TEXT NOT NULL,                -- ISO-8601 UTC
    updated     TEXT NOT NULL,                -- ISO-8601 UTC
    pdf_url     TEXT,
    ingested_at TEXT NOT NULL                 -- ISO-8601 UTC
);
CREATE INDEX IF NOT EXISTS idx_papers_published ON papers(published);

CREATE TABLE IF NOT EXISTS terms (
    term TEXT PRIMARY KEY,
    df   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS postings (
    term   TEXT NOT NULL,
    doc_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    tf     INTEGER NOT NULL,
    PRIMARY KEY (term, doc_id)
);
CREATE INDEX IF NOT EXISTS idx_postings_doc ON postings(doc_id);

CREATE TABLE IF NOT EXISTS doc_stats (
    doc_id TEXT PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    length INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id            TEXT PRIMARY KEY,
    thread_id         TEXT NOT NULL,
    variant           TEXT NOT NULL,
    question          TEXT NOT NULL,
    answer            TEXT NOT NULL,
    retrieved_ids     TEXT NOT NULL DEFAULT '[]',   -- JSON
    citations         TEXT NOT NULL DEFAULT '[]',   -- JSON
    flagged_citations TEXT NOT NULL DEFAULT '[]',   -- JSON (deviation)
    intent            TEXT,                         -- deviation
    model             TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    total_ms          REAL NOT NULL,
    llm_ms            REAL NOT NULL DEFAULT 0,
    tool_ms           REAL NOT NULL DEFAULT 0,
    tokens_in         INTEGER NOT NULL DEFAULT 0,
    tokens_out        INTEGER NOT NULL DEFAULT 0,
    error             TEXT                          -- deviation
);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);

CREATE TABLE IF NOT EXISTS node_timings (
    run_id      TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    node        TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    duration_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_node_timings_run ON node_timings(run_id);

CREATE TABLE IF NOT EXISTS eval_results (
    eval_id     TEXT NOT NULL,
    run_id      TEXT NOT NULL,
    question_id TEXT NOT NULL,
    metric      TEXT NOT NULL,
    score       REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_results_eval ON eval_results(eval_id);
```

- [ ] **Step 5: Implement the migration runner**

`src/radar/kb/migrate.py`:

```python
"""Numbered SQL migrations (``kb/migrations/NNNN_name.sql``) tracked in ``kb_meta.schema_version``.

The connection must be in autocommit mode (``isolation_level=None``); each migration runs in its
own explicit transaction together with the version bump, so a failing migration leaves the
database at the previous version.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources

_FILENAME_RE = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str


def load_migrations() -> list[Migration]:
    """Read packaged migration files, sorted by version."""
    directory = resources.files("radar.kb").joinpath("migrations")
    found: list[Migration] = []
    for entry in directory.iterdir():
        match = _FILENAME_RE.match(entry.name)
        if match is None:
            continue
        found.append(
            Migration(
                version=int(match.group(1)),
                name=match.group(2),
                sql=entry.read_text(encoding="utf-8"),
            )
        )
    found.sort(key=lambda m: m.version)
    versions = [m.version for m in found]
    if len(set(versions)) != len(versions):
        raise ValueError(f"duplicate migration versions: {versions}")
    return found


def current_version(conn: sqlite3.Connection) -> int:
    has_meta = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'kb_meta'"
    ).fetchone()
    if has_meta is None:
        return 0
    row = conn.execute("SELECT value FROM kb_meta WHERE key = 'schema_version'").fetchone()
    return int(row[0]) if row is not None else 0


def apply_migrations(
    conn: sqlite3.Connection, migrations: Sequence[Migration] | None = None
) -> int:
    """Apply every migration newer than the stored version; return the resulting version."""
    pending = list(migrations) if migrations is not None else load_migrations()
    version = current_version(conn)
    latest = max((m.version for m in pending), default=0)
    if version > latest:
        raise RuntimeError(
            f"database schema_version {version} is newer than this code supports ({latest})"
        )
    for migration in pending:
        if migration.version <= version:
            continue
        script = (
            "BEGIN;\n"
            f"{migration.sql}\n;\n"
            "INSERT INTO kb_meta(key, value) VALUES ('schema_version', "
            f"'{migration.version}') "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value;\n"
            "COMMIT;\n"
        )
        try:
            conn.executescript(script)
        except sqlite3.Error:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        version = migration.version
    return version
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_categories.py tests/unit/test_migrate.py -v`
Expected: 22 passed

- [ ] **Step 7: Verify the SQL file ships in the wheel (contract: "verify package data")**

Run: `uv build --wheel` and then `uv run python -c "import zipfile,glob; print([n for n in zipfile.ZipFile(glob.glob('dist/*.whl')[0]).namelist() if n.endswith('.sql')])"`
Expected: `['radar/kb/migrations/0001_init.sql']` (`dist/` is git-ignored; delete it afterwards.)

- [ ] **Step 8: Quality gate**

Run: `uv run ruff check; uv run ruff format --check .; uv run mypy --strict src; uv run pytest`
Expected: all clean; 90 passed

- [ ] **Step 9: Commit**

```bash
git add src/radar/kb/categories.py src/radar/kb/migrate.py src/radar/kb/migrations/0001_init.sql tests/unit/test_categories.py tests/unit/test_migrate.py
git commit -m "feat(kb): add category validation and numbered SQL migrations"
```

---

### Task 6: KnowledgeBase storage, indexing and stats (+ shared test fixtures)

**Files:**
- Create: `src/radar/kb/store.py`
- Create: `tests/conftest.py`, `tests/fixtures/papers_small.jsonl` (delete `tests/fixtures/.gitkeep`)
- Test: `tests/unit/test_store_papers.py`

**Interfaces:**
- Consumes: `tokenize` (Task 3), `apply_migrations` (Task 5), `Paper`, `UpsertResult`, `KBStats` (Task 2).
- Produces: `KnowledgeBase(db_path: Path | str)`, which creates the parent dir, opens sqlite3 with `check_same_thread=False`, `isolation_level=None`, WAL, `foreign_keys=ON` and `busy_timeout=5000`, then applies migrations. `":memory:"` is supported. Also `close()`, `__enter__`/`__exit__`, `upsert_papers(papers: list[Paper]) -> UpsertResult`, `get(paper_id: str) -> Paper | None`, `all_papers() -> Iterator[Paper]` (sorted by id), `stats() -> KBStats`, and the module constant `TITLE_WEIGHT = 2`. Every public method holds an internal `threading.Lock`. Test fixtures: `make_paper(**overrides) -> Paper` (fresh id `2401.000NN` per call, category `cs.CL`, published 2024-01-01 plus N days), `tmp_kb -> KnowledgeBase` (temp file, closed after the test), and `small_corpus -> list[Paper]` (20 fixture papers).

Upsert semantics (spec section 4.3): one `BEGIN IMMEDIATE` transaction per batch. Duplicate ids in a batch are collapsed (last wins). For an existing id, the old postings are removed first: `df` of each old term is decremented, terms reaching 0 are deleted, and the postings and doc_stats rows are removed. The paper row is then upserted. Its tokens are `tokenize(title) * 2 + tokenize(abstract)`, with tf counted from those tokens and `length = len(tokens)`. `doc_count` and `avg_doc_len` are recomputed into `kb_meta`. `ingested_at` defaults to now (UTC). Any exception rolls the whole batch back.

- [ ] **Step 1: Add the fixture corpus**

`tests/fixtures/papers_small.jsonl` (20 synthetic papers, one JSON object per line. Topics are deliberately distinct, with "language model" overlapping across many of them):

```json
{"id": "2404.10001", "title": "Sparse Attention Patterns for Efficient Transformers", "abstract": "We study sparse attention patterns that reduce the quadratic cost of self-attention in transformers. Block-sparse and sliding-window attention match dense attention quality on language modeling while cutting memory use by half.", "authors": ["Ada Lovelace", "Alan Turing"], "categories": ["cs.CL", "cs.LG"], "published": "2024-04-02T12:00:00+00:00", "updated": "2024-04-02T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10001"}
{"id": "2404.10002", "title": "Retrieval-Augmented Generation with Dense and Sparse Retrievers", "abstract": "Retrieval-augmented generation grounds language model answers in retrieved documents. We compare BM25 sparse retrieval with dense retrievers and show that hybrid retrieval improves answer accuracy on open-domain question answering.", "authors": ["Grace Hopper"], "categories": ["cs.CL", "cs.IR"], "published": "2024-04-05T12:00:00+00:00", "updated": "2024-04-05T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10002"}
{"id": "2404.10003", "title": "Tool-Using Language Model Agents for Web Navigation", "abstract": "We build language model agents that call external tools such as search engines and calculators. Agents plan multi-step actions for web navigation tasks and recover from tool errors with self-reflection.", "authors": ["Edsger Dijkstra", "Barbara Liskov"], "categories": ["cs.AI", "cs.CL"], "published": "2024-04-09T12:00:00+00:00", "updated": "2024-04-09T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10003"}
{"id": "2404.10004", "title": "Reward Modeling for Reinforcement Learning from Human Feedback", "abstract": "Reinforcement learning from human feedback aligns language models with human preferences. We analyze reward model overoptimization and propose ensemble reward models that reduce reward hacking during policy optimization.", "authors": ["Ada Lovelace", "Alan Turing"], "categories": ["cs.LG", "cs.AI"], "published": "2024-04-12T12:00:00+00:00", "updated": "2024-04-12T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10004"}
{"id": "2404.10005", "title": "Code Generation Benchmarks for Large Language Models", "abstract": "We introduce a benchmark of programming problems with unit tests to evaluate code generation by large language models. GPT-4 and LLaMA-3 solve most easy problems but struggle with algorithmic tasks.", "authors": ["Grace Hopper"], "categories": ["cs.SE", "cs.CL"], "published": "2024-04-16T12:00:00+00:00", "updated": "2024-04-16T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10005"}
{"id": "2404.10006", "title": "Low-Resource Neural Machine Translation with Multilingual Pretraining", "abstract": "Multilingual pretraining improves neural machine translation for low-resource languages. We translate between 40 languages and show that back-translation further boosts BLEU scores on low-resource pairs.", "authors": ["Edsger Dijkstra", "Barbara Liskov"], "categories": ["cs.CL"], "published": "2024-04-19T12:00:00+00:00", "updated": "2024-04-19T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10006"}
{"id": "2404.10007", "title": "Streaming Speech Recognition with Conformer Encoders", "abstract": "We present a streaming speech recognition system built on conformer encoders. Chunked attention keeps latency low while word error rate stays close to offline speech recognition models.", "authors": ["Ada Lovelace", "Alan Turing"], "categories": ["eess.AS", "cs.CL"], "published": "2024-04-23T12:00:00+00:00", "updated": "2024-04-23T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10007"}
{"id": "2404.10008", "title": "Latent Diffusion Models for High-Resolution Image Synthesis", "abstract": "Latent diffusion models generate high-resolution images by denoising in a compressed latent space. We improve image synthesis quality with a better noise schedule and classifier-free guidance.", "authors": ["Grace Hopper"], "categories": ["cs.CV"], "published": "2024-04-26T12:00:00+00:00", "updated": "2024-04-26T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10008"}
{"id": "2404.10009", "title": "Message Passing Graph Neural Networks for Molecule Property Prediction", "abstract": "Graph neural networks pass messages between atoms to predict molecule properties. We show that adding edge features and virtual nodes improves property prediction on chemistry benchmarks.", "authors": ["Edsger Dijkstra", "Barbara Liskov"], "categories": ["cs.LG"], "published": "2024-05-01T12:00:00+00:00", "updated": "2024-05-01T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10009"}
{"id": "2404.10010", "title": "Post-Training Quantization of Large Language Models to 4 Bits", "abstract": "Post-training quantization compresses large language models to 4-bit weights without retraining. Our quantization method keeps perplexity close to the 16-bit baseline and doubles inference throughput on consumer GPUs.", "authors": ["Ada Lovelace", "Alan Turing"], "categories": ["cs.LG", "cs.CL"], "published": "2024-05-04T12:00:00+00:00", "updated": "2024-05-04T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10010"}
{"id": "2404.10011", "title": "LoRA Adapters for Parameter-Efficient Fine-Tuning", "abstract": "Low-rank adapters enable parameter-efficient fine-tuning of large models. We fine-tune LLaMA-3 with LoRA adapters on instruction data and match full fine-tuning while training under one percent of the parameters.", "authors": ["Grace Hopper"], "categories": ["cs.CL", "cs.LG"], "published": "2024-05-08T12:00:00+00:00", "updated": "2024-05-08T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10011"}
{"id": "2404.10012", "title": "Detecting Hallucinations in Abstractive Summaries", "abstract": "Language models often hallucinate facts that are not supported by the source document. We detect hallucinations in abstractive summaries with an entailment classifier and reduce unsupported claims.", "authors": ["Edsger Dijkstra", "Barbara Liskov"], "categories": ["cs.CL"], "published": "2024-05-11T12:00:00+00:00", "updated": "2024-05-11T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10012"}
{"id": "2404.10013", "title": "Chain-of-Thought Prompting Improves Arithmetic Reasoning", "abstract": "Chain-of-thought prompting asks a language model to write intermediate reasoning steps. We find that chain-of-thought reasoning improves accuracy on arithmetic word problems and symbolic reasoning tasks.", "authors": ["Ada Lovelace", "Alan Turing"], "categories": ["cs.CL", "cs.AI"], "published": "2024-05-15T12:00:00+00:00", "updated": "2024-05-15T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10013"}
{"id": "2404.10014", "title": "Extractive and Abstractive Summarization of Scientific Articles", "abstract": "We compare extractive and abstractive summarization of long scientific articles. A two-stage system first selects salient sentences and then rewrites them into a fluent summary.", "authors": ["Grace Hopper"], "categories": ["cs.CL"], "published": "2024-05-18T12:00:00+00:00", "updated": "2024-05-18T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10014"}
{"id": "2404.10015", "title": "Aspect-Based Sentiment Analysis of Product Reviews", "abstract": "Aspect-based sentiment analysis identifies opinions about specific product aspects in customer reviews. Our model jointly extracts aspects and predicts sentiment polarity.", "authors": ["Edsger Dijkstra", "Barbara Liskov"], "categories": ["cs.CL"], "published": "2024-05-22T12:00:00+00:00", "updated": "2024-05-22T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10015"}
{"id": "2404.10016", "title": "Knowledge Graph Completion with Language Models", "abstract": "Knowledge graph completion predicts missing links between entities. We verbalize knowledge graph triples and use a language model to score candidate entities, improving link prediction.", "authors": ["Ada Lovelace", "Alan Turing"], "categories": ["cs.AI", "cs.CL"], "published": "2024-05-25T12:00:00+00:00", "updated": "2024-05-25T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10016"}
{"id": "2404.10017", "title": "Mixture-of-Experts Routing for Scalable Language Models", "abstract": "Mixture-of-experts layers route each token to a small subset of expert networks. We study load balancing for expert routing and train sparse models with more parameters at equal compute.", "authors": ["Grace Hopper"], "categories": ["cs.LG"], "published": "2024-05-29T12:00:00+00:00", "updated": "2024-05-29T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10017"}
{"id": "2404.10018", "title": "Extending the Context Window of Transformers to 128K Tokens", "abstract": "Long-context transformers must attend over very long inputs. We extend the context window to 128K tokens with rotary position interpolation and evaluate long-context retrieval and summarization.", "authors": ["Edsger Dijkstra", "Barbara Liskov"], "categories": ["cs.CL"], "published": "2024-06-01T12:00:00+00:00", "updated": "2024-06-01T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10018"}
{"id": "2404.10019", "title": "A Holistic Evaluation Benchmark for Language Model Safety", "abstract": "We propose a benchmark that evaluates language model safety across toxicity, bias, and jailbreak robustness. Evaluation of open models shows large gaps between safety and helpfulness.", "authors": ["Ada Lovelace", "Alan Turing"], "categories": ["cs.CL", "cs.AI"], "published": "2024-06-05T12:00:00+00:00", "updated": "2024-06-05T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10019"}
{"id": "2404.10020", "title": "Federated Learning with Differential Privacy on Mobile Devices", "abstract": "Federated learning trains models on mobile devices without sharing raw data. We add differential privacy to federated averaging and analyze the trade-off between privacy and accuracy.", "authors": ["Grace Hopper"], "categories": ["cs.LG", "cs.CR"], "published": "2024-06-08T12:00:00+00:00", "updated": "2024-06-08T12:00:00+00:00", "pdf_url": "https://arxiv.org/pdf/2404.10020"}
```

Delete `tests/fixtures/.gitkeep`.

- [ ] **Step 2: Add shared fixtures**

`tests/conftest.py`:

```python
"""Shared fixtures for all test suites."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from radar.kb.store import KnowledgeBase
from radar.models import Paper

FIXTURES_DIR = Path(__file__).parent / "fixtures"

PaperFactory = Callable[..., Paper]


@pytest.fixture
def make_paper() -> PaperFactory:
    """Factory: ``make_paper(title="...", categories=["cs.AI"])`` -> valid ``Paper``.

    Every call gets a fresh id ``2401.000NN`` and a published date one day later than the last.
    """
    counter = itertools.count(1)

    def _make(**overrides: Any) -> Paper:
        n = next(counter)
        published = datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=n)
        data: dict[str, Any] = {
            "id": f"2401.{n:05d}",
            "title": f"Synthetic paper number {n}",
            "abstract": "A synthetic abstract about transformers and language models.",
            "authors": ["Ada Lovelace"],
            "categories": ["cs.CL"],
            "published": published,
            "updated": published,
            "pdf_url": f"https://arxiv.org/pdf/2401.{n:05d}",
        }
        data.update(overrides)
        return Paper.model_validate(data)

    return _make


@pytest.fixture
def tmp_kb(tmp_path: Path) -> Iterator[KnowledgeBase]:
    """Empty, migrated KnowledgeBase on a temp file; closed after the test."""
    kb = KnowledgeBase(tmp_path / "radar.db")
    yield kb
    kb.close()


@pytest.fixture
def small_corpus() -> list[Paper]:
    """The 20 synthetic papers in ``tests/fixtures/papers_small.jsonl``."""
    lines = (FIXTURES_DIR / "papers_small.jsonl").read_text(encoding="utf-8").splitlines()
    return [Paper.model_validate_json(line) for line in lines if line.strip()]
```

- [ ] **Step 3: Write the failing tests**

`tests/unit/test_store_papers.py`:

```python
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from radar.kb.store import KnowledgeBase
from radar.models import Paper

PaperFactory = Callable[..., Paper]


def _rows(db: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    with sqlite3.connect(db) as conn:
        return conn.execute(sql, params).fetchall()


def _index_snapshot(db: Path) -> tuple[list[tuple[Any, ...]], ...]:
    return (
        _rows(db, "SELECT term, df FROM terms ORDER BY term"),
        _rows(db, "SELECT term, doc_id, tf FROM postings ORDER BY term, doc_id"),
        _rows(db, "SELECT doc_id, length FROM doc_stats ORDER BY doc_id"),
        _rows(db, "SELECT key, value FROM kb_meta WHERE key != 'schema_version' ORDER BY key"),
    )


class TestLifecycle:
    def test_creates_parent_directories_and_schema(self, tmp_path: Path) -> None:
        db = tmp_path / "nested" / "dir" / "radar.db"
        with KnowledgeBase(db) as kb:
            assert kb.stats().doc_count == 0
        assert db.exists()
        assert _rows(db, "SELECT value FROM kb_meta WHERE key = 'schema_version'") == [("1",)]

    def test_uses_wal_journal(self, tmp_path: Path) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db):
            assert _rows(db, "PRAGMA journal_mode") == [("wal",)]

    def test_reopening_existing_db_keeps_data(
        self, tmp_path: Path, make_paper: PaperFactory
    ) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db) as kb:
            kb.upsert_papers([make_paper(id="2401.00001")])
        with KnowledgeBase(db) as kb:
            assert kb.get("2401.00001") is not None

    def test_in_memory_database_supported(self, make_paper: PaperFactory) -> None:
        with KnowledgeBase(":memory:") as kb:
            kb.upsert_papers([make_paper()])
            assert kb.stats().doc_count == 1


class TestUpsert:
    def test_insert_then_get_roundtrip(
        self, tmp_kb: KnowledgeBase, make_paper: PaperFactory
    ) -> None:
        paper = make_paper(authors=["A", "B"], categories=["cs.AI", "cs.CL"])
        assert tmp_kb.upsert_papers([paper]).model_dump() == {"inserted": 1, "updated": 0}
        got = tmp_kb.get(paper.id)
        assert got is not None
        assert got.model_dump(exclude={"ingested_at"}) == paper.model_dump(exclude={"ingested_at"})
        assert got.ingested_at is not None and got.ingested_at.tzinfo is not None

    def test_get_missing_returns_none(self, tmp_kb: KnowledgeBase) -> None:
        assert tmp_kb.get("9999.99999") is None

    def test_empty_batch_is_noop(self, tmp_kb: KnowledgeBase) -> None:
        assert tmp_kb.upsert_papers([]).model_dump() == {"inserted": 0, "updated": 0}

    def test_title_counts_twice(self, tmp_path: Path, make_paper: PaperFactory) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db) as kb:
            kb.upsert_papers([make_paper(id="x1", title="alpha", abstract="alpha beta")])
        assert _rows(db, "SELECT term, tf FROM postings ORDER BY term") == [
            ("alpha", 3),
            ("beta", 1),
        ]
        assert _rows(db, "SELECT length FROM doc_stats") == [(4,)]

    def test_df_and_meta_bookkeeping(self, tmp_path: Path, make_paper: PaperFactory) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db) as kb:
            kb.upsert_papers(
                [
                    make_paper(id="d1", title="alpha", abstract="beta"),
                    make_paper(id="d2", title="gamma", abstract="alpha beta beta"),
                ]
            )
            assert _rows(db, "SELECT term, df FROM terms ORDER BY term") == [
                ("alpha", 2),
                ("beta", 2),
                ("gamma", 1),
            ]
            # Re-ingest d1 with different text: alpha/beta lose d1, zeta gains it.
            result = kb.upsert_papers([make_paper(id="d1", title="zeta", abstract="zeta")])
            assert result.model_dump() == {"inserted": 0, "updated": 1}
            assert _rows(db, "SELECT term, df FROM terms ORDER BY term") == [
                ("alpha", 1),
                ("beta", 1),
                ("gamma", 1),
                ("zeta", 1),
            ]
            assert _rows(db, "SELECT term FROM postings WHERE doc_id = 'd1'") == [("zeta",)]
            stats = kb.stats()
            assert stats.doc_count == 2
            assert stats.avg_doc_len == pytest.approx((3 + 5) / 2)

    def test_terms_with_zero_df_are_removed(self, tmp_path: Path, make_paper: PaperFactory) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db) as kb:
            kb.upsert_papers([make_paper(id="d1", title="unique", abstract="words here")])
            kb.upsert_papers([make_paper(id="d1", title="fresh", abstract="stuff")])
        assert _rows(db, "SELECT term FROM terms ORDER BY term") == [("fresh",), ("stuff",)]

    def test_reingest_identical_batch_is_idempotent(
        self, tmp_path: Path, small_corpus: list[Paper]
    ) -> None:
        db = tmp_path / "radar.db"
        with KnowledgeBase(db) as kb:
            first = kb.upsert_papers(small_corpus)
            snapshot = _index_snapshot(db)
            second = kb.upsert_papers(small_corpus)
            assert first.model_dump() == {"inserted": 20, "updated": 0}
            assert second.model_dump() == {"inserted": 0, "updated": 20}
            assert _index_snapshot(db) == snapshot

    def test_duplicate_ids_in_one_batch_last_wins(
        self, tmp_kb: KnowledgeBase, make_paper: PaperFactory
    ) -> None:
        a = make_paper(id="dup", title="first title")
        b = make_paper(id="dup", title="second title")
        assert tmp_kb.upsert_papers([a, b]).model_dump() == {"inserted": 1, "updated": 0}
        got = tmp_kb.get("dup")
        assert got is not None and got.title == "second title"
        assert tmp_kb.stats().doc_count == 1

    def test_failed_batch_rolls_back_everything(
        self, tmp_kb: KnowledgeBase, make_paper: PaperFactory, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tmp_kb.upsert_papers([make_paper(id="keep", title="kept")])
        before = tmp_kb.stats()

        def boom(text: str) -> list[str]:
            raise RuntimeError("tokenizer exploded")

        monkeypatch.setattr("radar.kb.store.tokenize", boom)
        with pytest.raises(RuntimeError):
            tmp_kb.upsert_papers([make_paper(id="new"), make_paper(id="keep", title="changed")])
        monkeypatch.undo()
        assert tmp_kb.get("new") is None
        kept = tmp_kb.get("keep")
        assert kept is not None and kept.title == "kept"
        assert tmp_kb.stats() == before

    def test_naive_and_offset_datetimes_are_normalised_to_utc(
        self, tmp_kb: KnowledgeBase, make_paper: PaperFactory
    ) -> None:
        ist = timezone(timedelta(hours=5, minutes=30))
        tmp_kb.upsert_papers(
            [
                make_paper(id="naive", published=datetime(2024, 3, 1, 12, 0)),
                make_paper(id="ist", published=datetime(2024, 3, 1, 5, 30, tzinfo=ist)),
            ]
        )
        naive = tmp_kb.get("naive")
        offset = tmp_kb.get("ist")
        assert naive is not None and offset is not None
        assert naive.published == datetime(2024, 3, 1, 12, 0, tzinfo=UTC)
        assert offset.published == datetime(2024, 3, 1, 0, 0, tzinfo=UTC)
        assert offset.published.utcoffset() == timedelta(0)

    def test_explicit_ingested_at_is_kept(
        self, tmp_kb: KnowledgeBase, make_paper: PaperFactory
    ) -> None:
        when = datetime(2024, 7, 1, 9, 0, tzinfo=UTC)
        tmp_kb.upsert_papers([make_paper(id="p", ingested_at=when)])
        got = tmp_kb.get("p")
        assert got is not None and got.ingested_at == when

    def test_all_papers_yields_every_paper_sorted_by_id(
        self, tmp_kb: KnowledgeBase, small_corpus: list[Paper]
    ) -> None:
        tmp_kb.upsert_papers(list(reversed(small_corpus)))
        ids = [p.id for p in tmp_kb.all_papers()]
        assert ids == sorted(p.id for p in small_corpus)


class TestStats:
    def test_empty_kb(self, tmp_kb: KnowledgeBase) -> None:
        s = tmp_kb.stats()
        assert s.doc_count == 0
        assert s.avg_doc_len == 0.0
        assert s.categories == {}
        assert s.earliest_published is None
        assert s.latest_published is None
        assert s.last_ingest is None

    def test_fixture_corpus(self, tmp_kb: KnowledgeBase, small_corpus: list[Paper]) -> None:
        tmp_kb.upsert_papers(small_corpus)
        s = tmp_kb.stats()
        assert s.doc_count == 20
        assert s.avg_doc_len > 0
        assert s.categories["cs.CL"] == 15
        assert s.categories["cs.CV"] == 1
        assert s.earliest_published == datetime(2024, 4, 2, 12, 0, tzinfo=UTC)
        assert s.latest_published == datetime(2024, 6, 8, 12, 0, tzinfo=UTC)
        assert s.last_ingest is not None


def test_concurrent_writers_and_readers(tmp_kb: KnowledgeBase, make_paper: PaperFactory) -> None:
    batches = [
        [make_paper(id=f"t{b}-{i}", title=f"thread batch {b}") for i in range(10)] for b in range(8)
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        writes = [pool.submit(tmp_kb.upsert_papers, batch) for batch in batches]
        reads = [pool.submit(tmp_kb.stats) for _ in range(16)]
        assert sum(f.result().inserted for f in writes) == 80
        for f in reads:
            assert 0 <= f.result().doc_count <= 80
    assert tmp_kb.stats().doc_count == 80
    assert len(list(tmp_kb.all_papers())) == 80
```

- [ ] **Step 4: Run them to verify they fail**

Run: `uv run pytest tests/unit/test_store_papers.py -v`
Expected: FAIL (collection error from `tests/conftest.py`) with `ModuleNotFoundError: No module named 'radar.kb.store'`

- [ ] **Step 5: Implement `store.py` (storage, indexing, stats)**

`src/radar/kb/store.py`:

```python
"""SQLite-backed knowledge base with an own inverted index and BM25 ranking.

This is the only module (with ``migrate.py``) that executes SQL against the radar database.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

from radar.kb.migrate import apply_migrations
from radar.kb.tokenizer import tokenize
from radar.models import KBStats, Paper, UpsertResult

TITLE_WEIGHT = 2


def _to_db(dt: datetime) -> str:
    """Normalize to UTC ISO-8601 (naive datetimes are assumed to already be UTC)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _from_db(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _opt_from_db(value: str | None) -> datetime | None:
    return _from_db(value) if value is not None else None


def _doc_tokens(paper: Paper) -> list[str]:
    return tokenize(paper.title) * TITLE_WEIGHT + tokenize(paper.abstract)


class KnowledgeBase:
    """Papers + inverted index + run/eval records in one SQLite file (WAL mode)."""

    def __init__(self, db_path: Path | str) -> None:
        path = str(db_path)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # isolation_level=None: autocommit; every write goes through an explicit transaction.
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        with self._lock:
            apply_migrations(self._conn)

    # -- lifecycle ---------------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> KnowledgeBase:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    # -- papers + index ------------------------------------------------------------

    def upsert_papers(self, papers: list[Paper]) -> UpsertResult:
        """Insert or replace papers and (re)index them in one transaction.

        Duplicate ids inside one batch: the last occurrence wins and is counted once.
        """
        latest: dict[str, Paper] = {}
        for paper in papers:
            latest[paper.id] = paper
        if not latest:
            return UpsertResult()
        now = _to_db(datetime.now(UTC))
        inserted = updated = 0
        with self._transaction() as conn:
            for paper in latest.values():
                exists = conn.execute("SELECT 1 FROM papers WHERE id = ?", (paper.id,)).fetchone()
                if exists is not None:
                    self._unindex(conn, paper.id)
                    updated += 1
                else:
                    inserted += 1
                conn.execute(
                    """
                    INSERT INTO papers (id, title, abstract, authors, categories, published,
                                        updated, pdf_url, ingested_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        title = excluded.title, abstract = excluded.abstract,
                        authors = excluded.authors, categories = excluded.categories,
                        published = excluded.published, updated = excluded.updated,
                        pdf_url = excluded.pdf_url, ingested_at = excluded.ingested_at
                    """,
                    (
                        paper.id,
                        paper.title,
                        paper.abstract,
                        json.dumps(paper.authors),
                        json.dumps(paper.categories),
                        _to_db(paper.published),
                        _to_db(paper.updated),
                        paper.pdf_url,
                        _to_db(paper.ingested_at) if paper.ingested_at is not None else now,
                    ),
                )
                self._index(conn, paper)
            self._refresh_meta(conn)
        return UpsertResult(inserted=inserted, updated=updated)

    @staticmethod
    def _unindex(conn: sqlite3.Connection, doc_id: str) -> None:
        old_terms = [
            (row[0],)
            for row in conn.execute("SELECT term FROM postings WHERE doc_id = ?", (doc_id,))
        ]
        conn.executemany("UPDATE terms SET df = df - 1 WHERE term = ?", old_terms)
        conn.executemany("DELETE FROM terms WHERE term = ? AND df <= 0", old_terms)
        conn.execute("DELETE FROM postings WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM doc_stats WHERE doc_id = ?", (doc_id,))

    @staticmethod
    def _index(conn: sqlite3.Connection, paper: Paper) -> None:
        tokens = _doc_tokens(paper)
        counts = Counter(tokens)
        conn.executemany(
            "INSERT INTO postings (term, doc_id, tf) VALUES (?, ?, ?)",
            [(term, paper.id, tf) for term, tf in counts.items()],
        )
        conn.executemany(
            "INSERT INTO terms (term, df) VALUES (?, 1) "
            "ON CONFLICT(term) DO UPDATE SET df = df + 1",
            [(term,) for term in counts],
        )
        conn.execute(
            "INSERT INTO doc_stats (doc_id, length) VALUES (?, ?)", (paper.id, len(tokens))
        )

    @staticmethod
    def _refresh_meta(conn: sqlite3.Connection) -> None:
        doc_count, avg_len = conn.execute(
            "SELECT COUNT(*), COALESCE(AVG(length), 0.0) FROM doc_stats"
        ).fetchone()
        conn.executemany(
            "INSERT INTO kb_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [("doc_count", str(doc_count)), ("avg_doc_len", repr(float(avg_len)))],
        )

    def _meta_counts(self) -> tuple[int, float]:
        rows = self._conn.execute(
            "SELECT key, value FROM kb_meta WHERE key IN ('doc_count', 'avg_doc_len')"
        ).fetchall()
        meta = {row["key"]: row["value"] for row in rows}
        return int(meta.get("doc_count", "0")), float(meta.get("avg_doc_len", "0"))

    @staticmethod
    def _row_to_paper(row: sqlite3.Row) -> Paper:
        return Paper(
            id=row["id"],
            title=row["title"],
            abstract=row["abstract"],
            authors=json.loads(row["authors"]),
            categories=json.loads(row["categories"]),
            published=_from_db(row["published"]),
            updated=_from_db(row["updated"]),
            pdf_url=row["pdf_url"],
            ingested_at=_from_db(row["ingested_at"]),
        )

    def get(self, paper_id: str) -> Paper | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        return self._row_to_paper(row) if row is not None else None

    def all_papers(self) -> Iterator[Paper]:
        """All papers ordered by id (rows are read eagerly, then converted lazily)."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM papers ORDER BY id").fetchall()
        return (self._row_to_paper(row) for row in rows)

    # -- stats ---------------------------------------------------------------------------

    def stats(self) -> KBStats:
        with self._lock:
            doc_count, avg_len = self._meta_counts()
            cat_rows = self._conn.execute(
                "SELECT c.value AS category, COUNT(*) AS n "
                "FROM papers, json_each(papers.categories) c "
                "GROUP BY c.value ORDER BY c.value"
            ).fetchall()
            span = self._conn.execute(
                "SELECT MIN(published), MAX(published), MAX(ingested_at) FROM papers"
            ).fetchone()
        return KBStats(
            doc_count=doc_count,
            avg_doc_len=avg_len,
            categories={row["category"]: row["n"] for row in cat_rows},
            earliest_published=_opt_from_db(span[0]),
            latest_published=_opt_from_db(span[1]),
            last_ingest=_opt_from_db(span[2]),
        )
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_store_papers.py -v`
Expected: 19 passed

- [ ] **Step 7: Quality gate**

Run: `uv run ruff check; uv run ruff format --check .; uv run mypy --strict src; uv run pytest`
Expected: all clean; 109 passed

- [ ] **Step 8: Commit**

```bash
git add -A src/radar/kb/store.py tests/conftest.py tests/fixtures tests/unit/test_store_papers.py
git commit -m "feat(kb): add KnowledgeBase storage with inverted index bookkeeping"
```

---

### Task 7: BM25 search with filters and snippets

**Files:**
- Create: `src/radar/kb/snippet.py`
- Modify: `src/radar/kb/store.py` (import block, add `_placeholders`, add `search`)
- Test: `tests/unit/test_snippet.py`, `tests/unit/test_store_search.py`

**Interfaces:**
- Consumes: `idf`, `term_score` (Task 4), `is_valid_category` (Task 5), `tokenize` (Task 3), `Hit` (Task 2), and `KnowledgeBase._meta_counts()` and `_lock` (Task 6).
- Produces: `KnowledgeBase.search(query: str, k: int = 5, *, categories: list[str] | None = None, since: date | None = None) -> list[Hit]` and `radar.kb.snippet.make_snippet(text: str, query_terms: Collection[str], width: int = 240) -> str` (plus `SNIPPET_WIDTH = 240`).

Search semantics (spec section 4.4):
- `k < 1` raises `ValueError("k must be >= 1")`.
- A malformed category raises `ValueError("invalid arXiv categories: [...]")`. Plan 03 maps both to MCP tool errors.
- Query terms are the unique `tokenize(query)` terms. No terms gives `[]`.
- **One** SQL query fetches `(doc_id, tf, df, length)` for postings of the query terms, joined with `terms`, `doc_stats` and `papers`, with the filters applied in SQL. `since` becomes `published >= since 00:00 UTC`. `categories` match if the paper has **any** of them (via `json_each`), and `[]` means no filter.
- `N` and `avg_doc_len` come from `kb_meta` (whole corpus), and BM25 is summed per doc in Python.
- Results are sorted by `(-score, id)` and truncated to top-k. A second small query loads title, abstract and published for those ids. Hits carry `make_snippet(abstract, terms)`.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_snippet.py`:

```python
from radar.kb.snippet import make_snippet
from radar.kb.tokenizer import tokenize

TEXT = (
    " ".join(f"w{i}" for i in range(100))
    + " Transformers rock. "
    + " ".join(f"z{i}" for i in range(100))
)


def test_short_text_returned_whole() -> None:
    assert make_snippet("Short   abstract\nwith newline.", tokenize("abstract")) == (
        "Short abstract with newline."
    )


def test_window_starts_shortly_before_first_match() -> None:
    s = make_snippet(TEXT, tokenize("transformer"), width=60)
    assert s.startswith("... w92 w93")
    assert "Transformers rock." in s
    assert s.endswith(" ...")
    assert len(s) <= 60 + len("... ") + len(" ...")


def test_no_match_falls_back_to_start() -> None:
    s = make_snippet(TEXT, tokenize("quantum"), width=20)
    assert s.startswith("w0 w1")
    assert s.endswith(" ...")


def test_empty_text() -> None:
    assert make_snippet("", ["x"]) == ""
    assert make_snippet("   ", ["x"]) == ""


def test_single_giant_word_is_truncated() -> None:
    assert make_snippet("x" * 1000, [], width=50) == "x" * 50
```

`tests/unit/test_store_search.py`:

```python
from collections.abc import Callable
from datetime import UTC, date, datetime

import pytest

from radar.kb.store import KnowledgeBase
from radar.models import Paper

PaperFactory = Callable[..., Paper]


@pytest.fixture
def greek_kb(tmp_kb: KnowledgeBase, make_paper: PaperFactory) -> KnowledgeBase:
    # Token streams (title counted twice):
    #   d1: alpha alpha beta                 len 3
    #   d2: gamma gamma alpha beta beta      len 5
    #   d3: delta delta epsilon              len 3
    # N = 3, avgdl = 11/3; df(alpha) = df(beta) = 2 -> idf = ln(1 + 1.5/2.5) = ln 1.6 = 0.470004
    tmp_kb.upsert_papers(
        [
            make_paper(id="d1", title="alpha", abstract="beta"),
            make_paper(id="d2", title="gamma", abstract="alpha beta beta"),
            make_paper(id="d3", title="delta", abstract="epsilon"),
        ]
    )
    return tmp_kb


class TestScoring:
    def test_single_term_hand_computed(self, greek_kb: KnowledgeBase) -> None:
        hits = greek_kb.search("alpha")
        # d1: tf=2, dl=3 -> 0.470004 * 5 / (2 + 1.5*(0.25 + 0.75*3/(11/3))) = 0.713109
        # d2: tf=1, dl=5 -> 0.470004 * 2.5 / (1 + 1.5*(0.25 + 0.75*5/(11/3))) = 0.403909
        assert [h.id for h in hits] == ["d1", "d2"]
        assert hits[0].score == pytest.approx(0.713109, abs=1e-5)
        assert hits[1].score == pytest.approx(0.403909, abs=1e-5)

    def test_multi_term_scores_add_up(self, greek_kb: KnowledgeBase) -> None:
        hits = greek_kb.search("alpha beta")
        # d1: 0.713109 + beta(tf=1, dl=3) 0.511885 = 1.224994
        # d2: 0.403909 + beta(tf=2, dl=5) 0.601168 = 1.005077
        assert [h.id for h in hits] == ["d1", "d2"]
        assert hits[0].score == pytest.approx(1.224994, abs=1e-5)
        assert hits[1].score == pytest.approx(1.005077, abs=1e-5)

    def test_query_is_tokenized_like_documents(self, greek_kb: KnowledgeBase) -> None:
        assert [h.id for h in greek_kb.search("The ALPHAS!")] == ["d1", "d2"]

    def test_repeated_query_terms_do_not_inflate_scores(self, greek_kb: KnowledgeBase) -> None:
        once = greek_kb.search("alpha")
        twice = greek_kb.search("alpha alpha alpha")
        assert [h.score for h in once] == [h.score for h in twice]

    def test_k_limits_results(self, greek_kb: KnowledgeBase) -> None:
        assert len(greek_kb.search("alpha beta", k=1)) == 1

    def test_ties_broken_by_id(self, tmp_kb: KnowledgeBase, make_paper: PaperFactory) -> None:
        tmp_kb.upsert_papers(
            [
                make_paper(id="b", title="identical words", abstract="x"),
                make_paper(id="a", title="identical words", abstract="x"),
            ]
        )
        assert [h.id for h in tmp_kb.search("identical")] == ["a", "b"]


class TestEdgeCases:
    def test_no_matching_terms(self, greek_kb: KnowledgeBase) -> None:
        assert greek_kb.search("omega") == []

    def test_empty_and_stopword_only_queries(self, greek_kb: KnowledgeBase) -> None:
        assert greek_kb.search("") == []
        assert greek_kb.search("   ") == []
        assert greek_kb.search("the of and") == []

    def test_punctuation_and_sql_metacharacters_are_harmless(self, greek_kb: KnowledgeBase) -> None:
        assert [h.id for h in greek_kb.search("alpha'; DROP TABLE papers; --")] == ["d1", "d2"]
        assert greek_kb.search('"%_*()') == []
        assert greek_kb.stats().doc_count == 3

    def test_empty_kb(self, tmp_kb: KnowledgeBase) -> None:
        assert tmp_kb.search("anything") == []

    @pytest.mark.parametrize("k", [0, -1])
    def test_invalid_k_rejected(self, greek_kb: KnowledgeBase, k: int) -> None:
        with pytest.raises(ValueError, match="k must be >= 1"):
            greek_kb.search("alpha", k=k)

    def test_very_long_query(self, greek_kb: KnowledgeBase) -> None:
        query = " ".join(f"word{i}" for i in range(5000)) + " alpha"
        assert [h.id for h in greek_kb.search(query)] == ["d1", "d2"]


class TestFilters:
    @pytest.fixture
    def filtered_kb(self, tmp_kb: KnowledgeBase, make_paper: PaperFactory) -> KnowledgeBase:
        tmp_kb.upsert_papers(
            [
                make_paper(
                    id="old-cl",
                    title="transformers",
                    categories=["cs.CL"],
                    published=datetime(2024, 1, 10, tzinfo=UTC),
                ),
                make_paper(
                    id="new-ai",
                    title="transformers",
                    categories=["cs.AI", "cs.LG"],
                    published=datetime(2024, 3, 1, 0, 0, tzinfo=UTC),
                ),
                make_paper(
                    id="new-cv",
                    title="transformers",
                    categories=["cs.CV"],
                    published=datetime(2024, 3, 5, 23, 59, tzinfo=UTC),
                ),
            ]
        )
        return tmp_kb

    def test_category_filter_matches_any(self, filtered_kb: KnowledgeBase) -> None:
        ids = {h.id for h in filtered_kb.search("transformers", categories=["cs.LG", "cs.CV"])}
        assert ids == {"new-ai", "new-cv"}

    def test_empty_category_list_means_no_filter(self, filtered_kb: KnowledgeBase) -> None:
        assert len(filtered_kb.search("transformers", categories=[])) == 3

    def test_unknown_but_valid_category_returns_nothing(self, filtered_kb: KnowledgeBase) -> None:
        assert filtered_kb.search("transformers", categories=["math.CO"]) == []

    def test_malformed_category_rejected(self, filtered_kb: KnowledgeBase) -> None:
        with pytest.raises(ValueError, match="invalid arXiv categories"):
            filtered_kb.search("transformers", categories=["cs.AI", "not a category"])

    def test_since_is_inclusive_of_the_whole_day(self, filtered_kb: KnowledgeBase) -> None:
        ids = {h.id for h in filtered_kb.search("transformers", since=date(2024, 3, 1))}
        assert ids == {"new-ai", "new-cv"}

    def test_since_after_everything(self, filtered_kb: KnowledgeBase) -> None:
        assert filtered_kb.search("transformers", since=date(2025, 1, 1)) == []

    def test_filters_combine(self, filtered_kb: KnowledgeBase) -> None:
        hits = filtered_kb.search(
            "transformers", categories=["cs.CL", "cs.CV"], since=date(2024, 2, 1)
        )
        assert [h.id for h in hits] == ["new-cv"]


class TestHitShape:
    def test_hit_fields_and_snippet(self, tmp_kb: KnowledgeBase, small_corpus: list[Paper]) -> None:
        tmp_kb.upsert_papers(small_corpus)
        hit = tmp_kb.search("conformer speech recognition", k=1)[0]
        assert hit.id == "2404.10007"
        assert hit.title == "Streaming Speech Recognition with Conformer Encoders"
        assert hit.published == datetime(2024, 4, 23, 12, 0, tzinfo=UTC)
        assert hit.score > 0
        assert "speech recognition" in hit.snippet
        assert len(hit.snippet) <= 250
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/unit/test_snippet.py tests/unit/test_store_search.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'radar.kb.snippet'` and `AttributeError: 'KnowledgeBase' object has no attribute 'search'`

- [ ] **Step 3: Implement the snippet helper**

`src/radar/kb/snippet.py`:

```python
"""Query-aware snippet extraction for search hits."""

from __future__ import annotations

from collections.abc import Collection

from radar.kb.tokenizer import tokenize

SNIPPET_WIDTH = 240
_LEAD_WORDS = 8  # words of context kept before the first matching word


def make_snippet(text: str, query_terms: Collection[str], width: int = SNIPPET_WIDTH) -> str:
    """Return ~``width`` characters of ``text`` starting shortly before the first query match.

    ``query_terms`` are already-tokenized terms (output of ``tokenize``). Whitespace is collapsed.
    ``"... "`` / ``" ..."`` mark text cut at the start / end. No match -> the start of the text.
    """
    words = text.split()
    if not words:
        return ""
    terms = set(query_terms)
    first = next((i for i, w in enumerate(words) if terms.intersection(tokenize(w))), 0)
    start = max(0, first - _LEAD_WORDS)
    picked: list[str] = []
    length = 0
    for word in words[start:]:
        extra = len(word) + (1 if picked else 0)
        if picked and length + extra > width:
            break
        picked.append(word[:width])
        length += extra
    snippet = " ".join(picked)
    if start > 0:
        snippet = "... " + snippet
    if start + len(picked) < len(words):
        snippet += " ..."
    return snippet
```

- [ ] **Step 4: Update the `store.py` imports**

Replace the whole import block at the top of `src/radar/kb/store.py` (everything from `import json` through the `from radar.models import ...` line) with:

```python
import json
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, time
from pathlib import Path
from types import TracebackType
from typing import Any

from radar.kb.bm25 import idf, term_score
from radar.kb.categories import is_valid_category
from radar.kb.migrate import apply_migrations
from radar.kb.snippet import make_snippet
from radar.kb.tokenizer import tokenize
from radar.models import Hit, KBStats, Paper, UpsertResult
```

- [ ] **Step 5: Add the `_placeholders` helper**

In `src/radar/kb/store.py`, directly above `def _doc_tokens(paper: Paper) -> list[str]:`, insert:

```python
def _placeholders(n: int) -> str:
    return ",".join("?" * n)


```

- [ ] **Step 6: Add `search`**

In `src/radar/kb/store.py`, insert this section between the end of `all_papers` and the `# -- stats ---` comment line:

```python
    # -- search ------------------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = 5,
        *,
        categories: list[str] | None = None,
        since: date | None = None,
    ) -> list[Hit]:
        """BM25 top-k. ``categories``: paper must have at least one (``[]`` = no filter).

        ``since``: papers published on or after that UTC date.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        if categories:
            bad = [c for c in categories if not is_valid_category(c)]
            if bad:
                raise ValueError(f"invalid arXiv categories: {bad}")
        terms = sorted(set(tokenize(query)))
        if not terms:
            return []
        sql = (
            "SELECT p.doc_id, p.tf, t.df, s.length "
            "FROM postings p "
            "JOIN terms t ON t.term = p.term "
            "JOIN doc_stats s ON s.doc_id = p.doc_id "
            "JOIN papers d ON d.id = p.doc_id "
            f"WHERE p.term IN ({_placeholders(len(terms))})"
        )
        params: list[Any] = list(terms)
        if since is not None:
            sql += " AND d.published >= ?"
            params.append(_to_db(datetime.combine(since, time.min, tzinfo=UTC)))
        if categories:
            sql += (
                " AND EXISTS (SELECT 1 FROM json_each(d.categories) c "
                f"WHERE c.value IN ({_placeholders(len(categories))}))"
            )
            params.extend(categories)

        with self._lock:
            n_docs, avg_len = self._meta_counts()
            rows = self._conn.execute(sql, params).fetchall()
            scores: dict[str, float] = {}
            for row in rows:
                contribution = term_score(row["tf"], row["length"], avg_len, idf(n_docs, row["df"]))
                scores[row["doc_id"]] = scores.get(row["doc_id"], 0.0) + contribution
            ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
            if not ranked:
                return []
            ids = [doc_id for doc_id, _ in ranked]
            detail_rows = self._conn.execute(
                "SELECT id, title, abstract, published FROM papers "
                f"WHERE id IN ({_placeholders(len(ids))})",
                ids,
            ).fetchall()
        details = {row["id"]: row for row in detail_rows}
        return [
            Hit(
                id=doc_id,
                title=details[doc_id]["title"],
                snippet=make_snippet(details[doc_id]["abstract"], terms),
                score=score,
                published=_from_db(details[doc_id]["published"]),
            )
            for doc_id, score in ranked
        ]
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_snippet.py tests/unit/test_store_search.py -v`
Expected: 26 passed

- [ ] **Step 8: Quality gate**

Run: `uv run ruff check; uv run ruff format --check .; uv run mypy --strict src; uv run pytest`
Expected: all clean; 135 passed

- [ ] **Step 9: Commit**

```bash
git add src/radar/kb/snippet.py src/radar/kb/store.py tests/unit/test_snippet.py tests/unit/test_store_search.py
git commit -m "feat(kb): add BM25 search with category/since filters and snippets"
```

---

### Task 8: Run records and eval results

**Files:**
- Modify: `src/radar/kb/store.py` (models import line, append a run-records section)
- Test: `tests/unit/test_store_runs.py`

**Interfaces:**
- Consumes: `KnowledgeBase._transaction()`, `_lock`, `_to_db`, `_from_db`, `_placeholders` (Tasks 6 and 7); `RunRecord`, `NodeTiming`, `EvalResult` (Task 2).
- Produces: `KnowledgeBase.record_run(run: RunRecord) -> None` (insert or replace the run and its node timings atomically), `list_runs(limit: int = 50) -> list[RunRecord]` (newest `created_at` first, ties by `run_id` desc, node timings populated in `started_at` order; `limit < 1` gives `[]`), `get_run(run_id: str) -> RunRecord | None`, and `record_eval_results(results: list[EvalResult]) -> None` (append-only; an empty list is a no-op). Plan 04's `KBRunRecorder` and plan 05's eval runner rely on these.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_store_runs.py`:

```python
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from radar.kb.store import KnowledgeBase
from radar.models import EvalResult, NodeTiming, RunRecord

T0 = datetime(2024, 6, 1, 12, 0, tzinfo=UTC)


def _run(run_id: str, minutes: int = 0, **overrides: object) -> RunRecord:
    created = T0 + timedelta(minutes=minutes)
    data: dict[str, object] = {
        "run_id": run_id,
        "thread_id": "thread-1",
        "variant": "graph",
        "question": "What is new in RAG?",
        "answer": "Hybrid retrieval helps [2404.10002].",
        "retrieved_ids": ["2404.10002", "2404.10001"],
        "citations": ["2404.10002"],
        "flagged_citations": ["9999.00000"],
        "intent": "search",
        "model": "fake:model",
        "created_at": created,
        "total_ms": 123.4,
        "llm_ms": 100.0,
        "tool_ms": 20.0,
        "tokens_in": 500,
        "tokens_out": 80,
        "node_timings": [
            NodeTiming(node="route", started_at=created, duration_ms=10.0),
            NodeTiming(
                node="retrieve", started_at=created + timedelta(seconds=1), duration_ms=20.0
            ),
        ],
    }
    data.update(overrides)
    return RunRecord.model_validate(data)


def test_record_and_get_roundtrip(tmp_kb: KnowledgeBase) -> None:
    run = _run("r1")
    tmp_kb.record_run(run)
    assert tmp_kb.get_run("r1") == run


def test_get_missing_run(tmp_kb: KnowledgeBase) -> None:
    assert tmp_kb.get_run("nope") is None


def test_optional_fields_roundtrip(tmp_kb: KnowledgeBase) -> None:
    run = _run("r2", intent=None, error="LLM parse failure", node_timings=[], variant="react")
    tmp_kb.record_run(run)
    assert tmp_kb.get_run("r2") == run


def test_list_runs_newest_first_with_limit(tmp_kb: KnowledgeBase) -> None:
    for i in range(5):
        tmp_kb.record_run(_run(f"r{i}", minutes=i))
    runs = tmp_kb.list_runs(limit=3)
    assert [r.run_id for r in runs] == ["r4", "r3", "r2"]
    assert all(len(r.node_timings) == 2 for r in runs)
    assert [t.node for t in runs[0].node_timings] == ["route", "retrieve"]


def test_list_runs_empty_and_nonpositive_limit(tmp_kb: KnowledgeBase) -> None:
    assert tmp_kb.list_runs() == []
    tmp_kb.record_run(_run("r1"))
    assert tmp_kb.list_runs(limit=0) == []


def test_record_run_twice_replaces_instead_of_duplicating(tmp_kb: KnowledgeBase) -> None:
    tmp_kb.record_run(_run("r1"))
    tmp_kb.record_run(_run("r1", answer="updated", node_timings=[]))
    runs = tmp_kb.list_runs()
    assert len(runs) == 1
    assert runs[0].answer == "updated"
    assert runs[0].node_timings == []


def test_record_eval_results(tmp_path: Path) -> None:
    db = tmp_path / "radar.db"
    with KnowledgeBase(db) as kb:
        kb.record_eval_results([])
        kb.record_eval_results(
            [
                EvalResult(
                    eval_id="e1", run_id="r1", question_id="q1", metric="recall@5", score=1.0
                ),
                EvalResult(eval_id="e1", run_id="r1", question_id="q1", metric="mrr", score=0.5),
            ]
        )
    with sqlite3.connect(db) as conn:
        rows = conn.execute(
            "SELECT eval_id, run_id, question_id, metric, score FROM eval_results ORDER BY metric"
        ).fetchall()
    assert rows == [("e1", "r1", "q1", "mrr", 0.5), ("e1", "r1", "q1", "recall@5", 1.0)]
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/unit/test_store_runs.py -v`
Expected: FAIL with `AttributeError: 'KnowledgeBase' object has no attribute 'record_run'`

- [ ] **Step 3: Update the models import**

In `src/radar/kb/store.py`, replace the line

```python
from radar.models import Hit, KBStats, Paper, UpsertResult
```

with

```python
from radar.models import EvalResult, Hit, KBStats, NodeTiming, Paper, RunRecord, UpsertResult
```

- [ ] **Step 4: Append the run-records section**

At the end of the `KnowledgeBase` class (after `stats`), append:

```python
    # -- run records -----------------------------------------------------------------------

    def record_run(self, run: RunRecord) -> None:
        """Insert or replace a run and its node timings."""
        with self._transaction() as conn:
            conn.execute("DELETE FROM node_timings WHERE run_id = ?", (run.run_id,))
            conn.execute("DELETE FROM runs WHERE run_id = ?", (run.run_id,))
            conn.execute(
                """
                INSERT INTO runs (run_id, thread_id, variant, question, answer, retrieved_ids,
                                  citations, flagged_citations, intent, model, created_at,
                                  total_ms, llm_ms, tool_ms, tokens_in, tokens_out, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.thread_id,
                    run.variant,
                    run.question,
                    run.answer,
                    json.dumps(run.retrieved_ids),
                    json.dumps(run.citations),
                    json.dumps(run.flagged_citations),
                    run.intent,
                    run.model,
                    _to_db(run.created_at),
                    run.total_ms,
                    run.llm_ms,
                    run.tool_ms,
                    run.tokens_in,
                    run.tokens_out,
                    run.error,
                ),
            )
            conn.executemany(
                "INSERT INTO node_timings (run_id, node, started_at, duration_ms) "
                "VALUES (?, ?, ?, ?)",
                [
                    (run.run_id, t.node, _to_db(t.started_at), t.duration_ms)
                    for t in run.node_timings
                ],
            )

    def _runs_from_rows(self, rows: list[sqlite3.Row]) -> list[RunRecord]:
        if not rows:
            return []
        ids = [row["run_id"] for row in rows]
        timing_rows = self._conn.execute(
            "SELECT run_id, node, started_at, duration_ms FROM node_timings "
            f"WHERE run_id IN ({_placeholders(len(ids))}) ORDER BY started_at, rowid",
            ids,
        ).fetchall()
        timings: dict[str, list[NodeTiming]] = {run_id: [] for run_id in ids}
        for t in timing_rows:
            timings[t["run_id"]].append(
                NodeTiming(
                    node=t["node"],
                    started_at=_from_db(t["started_at"]),
                    duration_ms=t["duration_ms"],
                )
            )
        return [
            RunRecord(
                run_id=row["run_id"],
                thread_id=row["thread_id"],
                variant=row["variant"],
                question=row["question"],
                answer=row["answer"],
                retrieved_ids=json.loads(row["retrieved_ids"]),
                citations=json.loads(row["citations"]),
                flagged_citations=json.loads(row["flagged_citations"]),
                intent=row["intent"],
                model=row["model"],
                created_at=_from_db(row["created_at"]),
                total_ms=row["total_ms"],
                llm_ms=row["llm_ms"],
                tool_ms=row["tool_ms"],
                tokens_in=row["tokens_in"],
                tokens_out=row["tokens_out"],
                error=row["error"],
                node_timings=timings[row["run_id"]],
            )
            for row in rows
        ]

    def list_runs(self, limit: int = 50) -> list[RunRecord]:
        """Most recent runs first, with node timings populated."""
        if limit < 1:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC, run_id DESC LIMIT ?", (limit,)
            ).fetchall()
            return self._runs_from_rows(rows)

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchall()
            runs = self._runs_from_rows(rows)
        return runs[0] if runs else None

    def record_eval_results(self, results: list[EvalResult]) -> None:
        if not results:
            return
        with self._transaction() as conn:
            conn.executemany(
                "INSERT INTO eval_results (eval_id, run_id, question_id, metric, score) "
                "VALUES (?, ?, ?, ?, ?)",
                [(r.eval_id, r.run_id, r.question_id, r.metric, r.score) for r in results],
            )
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_store_runs.py -v`
Expected: 7 passed

- [ ] **Step 6: Quality gate**

Run: `uv run ruff check; uv run ruff format --check .; uv run mypy --strict src; uv run pytest`
Expected: all clean; 142 passed

- [ ] **Step 7: Commit**

```bash
git add src/radar/kb/store.py tests/unit/test_store_runs.py
git commit -m "feat(kb): persist run records, node timings and eval results"
```

---

### Task 9: FTS5 baseline and the BM25-vs-FTS5 agreement check

**Files:**
- Create: `src/radar/kb/fts_baseline.py`
- Test: `tests/unit/test_fts_baseline.py`, `tests/integration/test_bm25_vs_fts5.py` (delete `tests/integration/.gitkeep`)

**Interfaces:**
- Consumes: `STOPWORDS` (Task 3), `Paper` (Task 2), and `KnowledgeBase.upsert_papers/search/all_papers` with the `tmp_kb` and `small_corpus` fixtures (Tasks 6 and 7).
- Produces: `FTS5Baseline(papers: Iterable[Paper])`, an in-memory FTS5 table `docs(id UNINDEXED, title, abstract)` using the `porter unicode61` tokenizer. `search(query: str, k: int = 5) -> list[str]` returns ids ranked by `bm25(docs, 0.0, 2.0, 1.0)` (title weight 2.0) with ties broken by id. Queries become OR-of-quoted-words with stopwords dropped, and `[]` is returned for degenerate queries or `k < 1`. Also provides `close()`. Plan 05 uses it for the "own BM25 vs FTS5" retrieval comparison.

Why agreement and not equality: the two rankers use different stemmers (ours vs porter) and apply title weight differently (token duplication vs column weight). The prototype showed identical top-5 sets for all 20 queries on the fixture corpus. The test requires top-1 equality on every query and a mean overlap@5 of at least 0.8, which leaves room for harmless tie or stemming differences.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_fts_baseline.py`:

```python
from collections.abc import Callable

from radar.kb.fts_baseline import FTS5Baseline
from radar.models import Paper

PaperFactory = Callable[..., Paper]


def test_title_match_outranks_abstract_match(make_paper: PaperFactory) -> None:
    fts = FTS5Baseline(
        [
            make_paper(id="abs", title="unrelated words", abstract="diffusion appears here once"),
            make_paper(id="tit", title="diffusion", abstract="unrelated words appear here"),
        ]
    )
    assert fts.search("diffusion") == ["tit", "abs"]
    fts.close()


def test_or_semantics_and_k(make_paper: PaperFactory) -> None:
    fts = FTS5Baseline(
        [
            make_paper(id="a", title="graph networks", abstract="x"),
            make_paper(id="b", title="speech", abstract="y"),
            make_paper(id="c", title="nothing", abstract="z"),
        ]
    )
    assert set(fts.search("graph speech", k=5)) == {"a", "b"}
    assert len(fts.search("graph speech", k=1)) == 1
    fts.close()


def test_degenerate_queries_return_empty(make_paper: PaperFactory) -> None:
    fts = FTS5Baseline([make_paper(id="a", title="graph", abstract="x")])
    assert fts.search("") == []
    assert fts.search("the of") == []
    assert fts.search('"*^()') == []
    assert fts.search("graph", k=0) == []
    fts.close()
```

`tests/integration/test_bm25_vs_fts5.py`:

```python
"""Property-style check: our BM25 ranking agrees with SQLite FTS5's bm25() on the fixture corpus.

The two rankers differ in tokenization (our stemmer vs porter) and in how title weight is applied
(token duplication vs column weight), so exact score equality is not expected; ranking agreement
on topical queries is.
"""

from collections.abc import Iterator

import pytest

from radar.kb.fts_baseline import FTS5Baseline
from radar.kb.store import KnowledgeBase
from radar.models import Paper

QUERIES = [
    "sparse attention transformers",
    "retrieval augmented generation",
    "language model agents tools",
    "reinforcement learning human feedback reward",
    "code generation benchmark",
    "machine translation low-resource",
    "speech recognition streaming",
    "diffusion image synthesis",
    "graph neural networks molecules",
    "quantization 4-bit",
    "LoRA fine-tuning adapters",
    "hallucination detection summaries",
    "chain-of-thought reasoning arithmetic",
    "sentiment analysis reviews",
    "knowledge graph completion",
    "mixture of experts routing",
    "long context window",
    "safety benchmark evaluation",
    "federated learning privacy",
    "language models",
]


@pytest.fixture
def rankers(
    tmp_kb: KnowledgeBase, small_corpus: list[Paper]
) -> Iterator[tuple[KnowledgeBase, FTS5Baseline]]:
    tmp_kb.upsert_papers(small_corpus)
    fts = FTS5Baseline(tmp_kb.all_papers())
    yield tmp_kb, fts
    fts.close()


def _overlap_at_k(a: list[str], b: list[str], k: int = 5) -> float:
    a, b = a[:k], b[:k]
    denom = min(len(a), len(b))
    return len(set(a) & set(b)) / denom if denom else 1.0


@pytest.mark.parametrize("query", QUERIES)
def test_top1_agrees(rankers: tuple[KnowledgeBase, FTS5Baseline], query: str) -> None:
    kb, fts = rankers
    ours = [h.id for h in kb.search(query, k=5)]
    theirs = fts.search(query, k=5)
    assert ours and theirs
    assert ours[0] == theirs[0], f"{query!r}: ours={ours} fts5={theirs}"


def test_mean_overlap_at_5(rankers: tuple[KnowledgeBase, FTS5Baseline]) -> None:
    kb, fts = rankers
    overlaps = [
        _overlap_at_k([h.id for h in kb.search(q, k=5)], fts.search(q, k=5)) for q in QUERIES
    ]
    assert sum(overlaps) / len(overlaps) >= 0.8


def test_every_paper_is_findable_by_its_own_title(
    rankers: tuple[KnowledgeBase, FTS5Baseline], small_corpus: list[Paper]
) -> None:
    kb, fts = rankers
    for paper in small_corpus:
        assert kb.search(paper.title, k=1)[0].id == paper.id
        assert fts.search(paper.title, k=1) == [paper.id]
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/unit/test_fts_baseline.py tests/integration/test_bm25_vs_fts5.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'radar.kb.fts_baseline'`

- [ ] **Step 3: Implement**

`src/radar/kb/fts_baseline.py`:

```python
"""SQLite FTS5 reference ranker, used ONLY in tests/evals to sanity-check our own BM25."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from collections.abc import Iterable

from radar.kb.tokenizer import STOPWORDS
from radar.models import Paper

_WORD_RE = re.compile(r"[^\W_]+")


class FTS5Baseline:
    """In-memory FTS5 index over title + abstract, ranked by FTS5's bm25() (title weight 2.0)."""

    def __init__(self, papers: Iterable[Paper]) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute(
            "CREATE VIRTUAL TABLE docs USING fts5("
            "id UNINDEXED, title, abstract, tokenize = 'porter unicode61')"
        )
        self._conn.executemany(
            "INSERT INTO docs (id, title, abstract) VALUES (?, ?, ?)",
            ((p.id, p.title, p.abstract) for p in papers),
        )
        self._conn.commit()

    def search(self, query: str, k: int = 5) -> list[str]:
        """Ids of the top-k documents matching ANY query word (OR semantics, like our BM25)."""
        if k < 1:
            return []
        words = [
            w
            for w in _WORD_RE.findall(unicodedata.normalize("NFKC", query).lower())
            if w not in STOPWORDS
        ]
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in dict.fromkeys(words))
        rows = self._conn.execute(
            # bm25() returns lower = better; weights are per column: id, title, abstract.
            "SELECT id FROM docs WHERE docs MATCH ? ORDER BY bm25(docs, 0.0, 2.0, 1.0), id LIMIT ?",
            (match, k),
        ).fetchall()
        return [row[0] for row in rows]

    def close(self) -> None:
        self._conn.close()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_fts_baseline.py tests/integration/test_bm25_vs_fts5.py -v`
Expected: 25 passed

If a `test_top1_agrees[...]` case fails, print both rankings for that query (the assertion message already includes them). The fix belongs in the tokenizer or the scoring. Do not edit the fixture corpus or loosen thresholds to make it pass.

- [ ] **Step 5: Full quality gate**

Run: `uv run ruff check; uv run ruff format --check .; uv run mypy --strict src; uv run pytest`
Expected: all clean; 167 passed

Run: `uv run pre-commit run --all-files`
Expected: every hook `Passed`

- [ ] **Step 6: Commit**

```bash
git add -A src/radar/kb/fts_baseline.py tests/unit/test_fts_baseline.py tests/integration
git commit -m "test(kb): add FTS5 reference ranker and BM25 agreement check"
```

---

## Done criteria for Plan 01

- `uv sync` installs everything, and `uv run radar version` prints `radar 0.1.0`.
- `uv run ruff check`, `uv run ruff format --check .`, `uv run mypy --strict src` and `uv run pytest` are all clean (about 167 tests, no network).
- `KnowledgeBase` exposes every contract method: `upsert_papers`, `get`, `search`, `stats`, `record_run`, `list_runs`, `get_run`, `record_eval_results`, `all_papers`, `close`, and the context manager.
- `FTS5Baseline`, `is_valid_category`/`CATEGORY_RE`, `tokenize`/`stem`/`STOPWORDS` and `idf`/`term_score`/`K1`/`B` exist with the contract signatures.
