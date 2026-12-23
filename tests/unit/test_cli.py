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
