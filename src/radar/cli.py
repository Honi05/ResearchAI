"""Typer CLI entry point (`radar`). Later plans append commands in delimited sections."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from radar import __version__
from radar.config import get_settings
from radar.ingest.arxiv_client import ArxivClient, build_search_query
from radar.ingest.service import IngestService
from radar.kb.store import KnowledgeBase
from radar.models import IngestResult, KBStats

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


# ---------------------------------------------------------------------------
# Plan 02: `radar ingest` and `radar kb stats`
# ---------------------------------------------------------------------------

TOP_CATEGORIES = 15


async def _run_ingest(
    db_path: Path,
    *,
    category: str | None,
    query: str | None,
    max_results: int,
    since: date | None,
) -> IngestResult:
    with KnowledgeBase(db_path) as kb:
        async with ArxivClient() as client:
            return await IngestService(kb, client).ingest(
                category=category,
                query=query,
                max_results=max_results,
                since=since,
            )


@app.command("ingest")
def ingest_command(
    category: Annotated[
        str | None, typer.Option("--category", "-c", help="arXiv category, e.g. cs.AI")
    ] = None,
    query: Annotated[
        str | None,
        typer.Option("--query", "-q", help="Free-text words (ANDed) or arXiv field syntax"),
    ] = None,
    max_results: Annotated[
        int, typer.Option("--max-results", "-n", min=1, max=2000, help="Papers to fetch")
    ] = 100,
    days: Annotated[
        int | None,
        typer.Option("--days", "-d", min=1, help="Only papers submitted in the last N days"),
    ] = None,
) -> None:
    """Fetch recent arXiv papers into the knowledge base."""
    if not (category or query):
        raise typer.BadParameter("provide --category and/or --query")
    since = (datetime.now(UTC) - timedelta(days=days)).date() if days else None
    try:
        build_search_query(category=category, query=query, since=since)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    settings = get_settings()
    result = asyncio.run(
        _run_ingest(
            settings.db_path,
            category=category,
            query=query,
            max_results=max_results,
            since=since,
        )
    )
    console = Console()
    console.print(
        f"Fetched [bold]{result.fetched}[/bold], inserted [green]{result.inserted}[/green], "
        f"updated [cyan]{result.updated}[/cyan] -> {settings.db_path}",
        soft_wrap=True,
    )
    if result.errors:
        err = Console(stderr=True)
        for message in result.errors:
            err.print(f"[red]error:[/red] {message}", highlight=False, soft_wrap=True)
        raise typer.Exit(code=1)


def _fmt_dt(value: datetime | None) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC") if value else "-"


def _stats_tables(stats: KBStats) -> tuple[Table, Table]:
    overview = Table(title="Knowledge base", show_header=False)
    overview.add_column("metric", style="bold")
    overview.add_column("value")
    overview.add_row("Documents", str(stats.doc_count))
    overview.add_row("Avg doc length", f"{stats.avg_doc_len:.1f}")
    overview.add_row("Earliest published", _fmt_dt(stats.earliest_published))
    overview.add_row("Latest published", _fmt_dt(stats.latest_published))
    overview.add_row("Last ingest", _fmt_dt(stats.last_ingest))

    cats = Table(title=f"Top categories (of {len(stats.categories)})")
    cats.add_column("Category")
    cats.add_column("Papers", justify="right")
    ranked = sorted(stats.categories.items(), key=lambda kv: (-kv[1], kv[0]))
    for name, count in ranked[:TOP_CATEGORIES]:
        cats.add_row(name, str(count))
    return overview, cats


@kb_app.command("stats")
def kb_stats_command() -> None:
    """Show knowledge base statistics."""
    settings = get_settings()
    with KnowledgeBase(settings.db_path) as kb:
        stats = kb.stats()
    console = Console()
    for table in _stats_tables(stats):
        console.print(table)


# --- Plan 03: MCP server -----------------------------------------------------------------
@app.command("mcp")
def mcp_command(
    http: Annotated[
        str | None,
        typer.Option(
            "--http",
            metavar="ADDR",
            help="Serve streamable HTTP on HOST:PORT or :PORT (127.0.0.1) instead of stdio.",
        ),
    ] = None,
    allow_write: Annotated[
        bool, typer.Option("--allow-write", help="Also expose the ingest_arxiv write tool.")
    ] = False,
) -> None:
    """Run the Research Radar MCP server (stdio by default)."""
    # Lazy imports: `radar mcp` is spawned once per session, so import time is startup latency.
    from radar.mcp_server import server as mcp_server
    from radar.mcp_server.validation import parse_http_addr

    if http is not None:
        try:
            parse_http_addr(http)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--http") from exc
    mcp_server.run_server(get_settings(), http=http, allow_write=allow_write)


# --- Plan 04: ask / chat ----------------------------------------------------
def _register_plan04_commands() -> None:
    from radar.cli_ask import ask_command, chat_command

    app.command("ask")(ask_command)
    app.command("chat")(chat_command)


_register_plan04_commands()

# --- Plan 05: eval commands ---------------------------------------------------
from radar.evals.cli import eval_app  # noqa: E402

app.add_typer(eval_app, name="eval")


# --- Plan 06: web UI -------------------------------------------------------


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535, help="Port to listen on.")] = 8000,
) -> None:
    """Run the web UI and API (FastAPI + HTMX) with uvicorn."""
    import uvicorn

    from radar.api.app import create_app

    settings = get_settings()
    typer.echo(f"Research Radar web UI on http://{host}:{port}  (model {settings.model})")
    # No --reload/workers: on Windows uvicorn then keeps the Proactor event loop,
    # which the stdio MCP subprocess needs.
    uvicorn.run(create_app(settings), host=host, port=port, log_level=settings.log_level.lower())


# --- Plan 07: `radar kb load` ------------------------------------------------------------
@kb_app.command("load")
def kb_load(
    path: Annotated[Path, typer.Argument(help="JSONL file, one Paper JSON object per line.")],
    batch_size: Annotated[
        int, typer.Option("--batch-size", min=1, help="Papers per upsert transaction.")
    ] = 500,
) -> None:
    """Load papers from a JSONL file (e.g. eval/corpus.jsonl) into the KB. No network."""
    from radar.kb.jsonl import PaperLineError, read_papers_jsonl, upsert_batched

    settings = get_settings()
    try:
        papers = read_papers_jsonl(path)  # validate the whole file before touching the DB
    except FileNotFoundError:
        typer.echo(f"error: file not found: {path}", err=True)
        raise typer.Exit(code=2) from None
    except PaperLineError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    except (OSError, UnicodeDecodeError) as exc:
        typer.echo(f"error: cannot read {path}: {exc}", err=True)
        raise typer.Exit(code=1) from None
    with KnowledgeBase(settings.db_path) as kb:
        result = upsert_batched(kb, papers, batch_size=batch_size)
    total = result.inserted + result.updated
    typer.echo(
        f"loaded {total} papers (inserted={result.inserted}, updated={result.updated}) "
        f"into {settings.db_path}"
    )


# --- end Plan 07: `radar kb load` --------------------------------------------------------
