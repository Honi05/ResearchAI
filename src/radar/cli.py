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
