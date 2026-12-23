"""`radar ask` / `radar chat` commands: live node progress, answer, citations, timings.

Heavy imports (langgraph, model providers) happen inside the commands so that
`radar --help` / `radar version` stay fast.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from radar.config import Settings, get_settings
from radar.models import RunRecord, Variant

if TYPE_CHECKING:
    from radar.graph.events import GraphEvent
    from radar.graph.runtime import Runtime

logger = logging.getLogger(__name__)

EXIT_WORDS = {"exit", "quit", "/exit", "/quit"}


def resolve_settings(model: str | None) -> Settings:
    from radar.llm.factory import parse_model_spec

    settings = get_settings()
    if model is None:
        return settings
    try:
        parse_model_spec(model)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--model") from exc
    return settings.model_copy(update={"model": model})


def resolve_variant(variant: str) -> Variant:
    if variant == "graph":
        return "graph"
    if variant == "react":
        return "react"
    raise typer.BadParameter("must be 'graph' or 'react'", param_hint="--variant")


def describe_node(event: GraphEvent) -> str:
    data = dict(event.data)
    duration = data.pop("duration_ms", None)
    timing = f" [dim]{duration:.0f} ms[/]" if isinstance(duration, int | float) else ""
    details = " ".join(f"{k}={escape(str(v))}" for k, v in data.items())
    return f"[green]done[/] [bold]{event.node}[/]{timing} {details}".rstrip()


def render_run(run: RunRecord, console: Console) -> None:
    from radar.graph.citations import arxiv_url

    console.print(Panel(Markdown(run.answer or "_(no answer)_"), title="Answer", expand=True))
    if run.citations:
        console.print("[bold]Citations[/]")
        for cid in run.citations:
            url = arxiv_url(cid)
            console.print(f"  [{escape(cid)}] [link={url}]{url}[/link]")
    if run.flagged_citations:
        flagged = ", ".join(run.flagged_citations)
        console.print(f"[yellow]Removed citations not among retrieved papers:[/] {escape(flagged)}")
    table = Table(title="Timing", show_header=True, header_style="bold")
    table.add_column("node")
    table.add_column("ms", justify="right")
    for timing in run.node_timings:
        table.add_row(timing.node, f"{timing.duration_ms:.0f}")
    table.add_section()
    table.add_row("total", f"{run.total_ms:.0f}")
    table.add_row("llm", f"{run.llm_ms:.0f}")
    table.add_row("tools (MCP)", f"{run.tool_ms:.0f}")
    console.print(table)
    console.print(
        f"[dim]tokens in/out: {run.tokens_in}/{run.tokens_out} | model: {escape(run.model)} | "
        f"run: {run.run_id}[/]"
    )
    if run.error:
        console.print(f"[yellow]warnings:[/] {escape(run.error)}")
    console.print(f"[dim]thread: {run.thread_id} (follow up with --thread {run.thread_id})[/]")


async def stream_and_render(
    runtime: Runtime, question: str, thread_id: str | None, console: Console
) -> RunRecord | None:
    run: RunRecord | None = None
    with console.status("[bold]thinking...[/]") as status:
        async for event in runtime.stream(question, thread_id):
            if event.type == "node":
                console.print(describe_node(event))
                status.update(f"[bold]after {event.node}...[/]")
            elif event.type == "final":
                run = RunRecord.model_validate(event.data["run"])
            elif event.type == "error":
                message = str(event.data.get("message", "unknown error"))
                console.print(f"[red]error:[/] {escape(message)}")
                return None
    if run is not None:
        render_run(run, console)
    return run


def _banner(console: Console, settings: Settings, variant: Variant) -> None:
    from radar.tracing.langsmith import langsmith_enabled

    tracing = "on" if langsmith_enabled() else "off"
    console.print(
        f"[dim]model {escape(settings.model)} | variant {variant} | LangSmith {tracing}[/]"
    )


async def _ask(
    settings: Settings, variant: Variant, question: str, thread: str | None, console: Console
) -> bool:
    from radar.graph import runtime as runtime_module

    async with runtime_module.open_runtime(settings, variant=variant) as runtime:
        _banner(console, settings, variant)
        return await stream_and_render(runtime, question, thread, console) is not None


async def _chat(
    settings: Settings,
    variant: Variant,
    thread: str | None,
    console: Console,
    read_line: Callable[[], str],
) -> None:
    from radar.graph import runtime as runtime_module

    thread_id = thread or runtime_module.new_thread_id()
    async with runtime_module.open_runtime(settings, variant=variant) as runtime:
        _banner(console, settings, variant)
        console.print(f"[dim]thread {thread_id} - '/new' starts a new thread, 'exit' quits[/]")
        while True:
            try:
                line = read_line()
            except (EOFError, KeyboardInterrupt):
                break
            question = line.strip()
            if not question:
                continue
            if question.lower() in EXIT_WORDS:
                break
            if question == "/new":
                thread_id = runtime_module.new_thread_id()
                console.print(f"[dim]new thread {thread_id}[/]")
                continue
            await stream_and_render(runtime, question, thread_id, console)
    console.print(f"[dim]bye - resume with: radar chat --thread {thread_id}[/]")


def _fail(console: Console, exc: Exception) -> typer.Exit:
    from radar.mcp_client import RadarConnectionError

    logger.debug("command failed", exc_info=exc)
    message = str(exc) if isinstance(exc, RadarConnectionError) else f"{type(exc).__name__}: {exc}"
    console.print(f"[red]error:[/] {escape(message)}")
    return typer.Exit(1)


def ask_command(
    question: Annotated[str, typer.Argument(help="Question about papers in the knowledge base.")],
    thread: Annotated[
        str | None, typer.Option("--thread", help="Continue an earlier conversation thread.")
    ] = None,
    variant: Annotated[str, typer.Option("--variant", help="graph | react")] = "graph",
    model: Annotated[
        str | None, typer.Option("--model", help="Model spec, e.g. claude-code:sonnet.")
    ] = None,
) -> None:
    """Ask one question; shows node progress, the cited answer and a timing table."""
    settings = resolve_settings(model)
    chosen = resolve_variant(variant)
    if not question.strip():
        raise typer.BadParameter("question must not be empty", param_hint="QUESTION")
    console = Console()
    try:
        ok = asyncio.run(_ask(settings, chosen, question, thread, console))
    except Exception as exc:
        raise _fail(console, exc) from exc
    if not ok:
        raise typer.Exit(1)


def chat_command(
    thread: Annotated[
        str | None, typer.Option("--thread", help="Resume an earlier conversation thread.")
    ] = None,
    variant: Annotated[str, typer.Option("--variant", help="graph | react")] = "graph",
    model: Annotated[
        str | None, typer.Option("--model", help="Model spec, e.g. claude-code:sonnet.")
    ] = None,
) -> None:
    """Interactive multi-turn chat; follow-ups share one checkpointed thread."""
    settings = resolve_settings(model)
    chosen = resolve_variant(variant)
    console = Console()

    def read_line() -> str:
        return console.input("[bold cyan]you>[/] ")

    try:
        asyncio.run(_chat(settings, chosen, thread, console, read_line))
    except Exception as exc:
        raise _fail(console, exc) from exc
