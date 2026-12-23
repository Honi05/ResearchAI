from typing import Any

import pytest
from typer.testing import CliRunner

from radar.cli import app
from radar.mcp_server import server as mcp_server

runner = CliRunner()


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    recorded: list[dict[str, Any]] = []

    def fake_run_server(
        settings: Any, *, http: str | None = None, allow_write: bool = False
    ) -> None:
        recorded.append({"http": http, "allow_write": allow_write, "db": settings.db_path})

    monkeypatch.setattr(mcp_server, "run_server", fake_run_server)
    return recorded


def test_mcp_defaults_to_stdio_read_only(calls: list[dict[str, Any]], monkeypatch) -> None:
    monkeypatch.setenv("RADAR_DB_PATH", "some/where.db")
    result = runner.invoke(app, ["mcp"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert calls[0]["http"] is None
    assert calls[0]["allow_write"] is False
    assert str(calls[0]["db"]).replace("\\", "/") == "some/where.db"


def test_mcp_http_and_allow_write(calls: list[dict[str, Any]]) -> None:
    result = runner.invoke(app, ["mcp", "--http", ":8765", "--allow-write"])
    assert result.exit_code == 0, result.output
    assert calls == [{"http": ":8765", "allow_write": True, "db": calls[0]["db"]}]


def test_mcp_rejects_bad_http_address_before_starting(calls: list[dict[str, Any]]) -> None:
    result = runner.invoke(app, ["mcp", "--http", "not-an-address"])
    assert result.exit_code == 2
    assert calls == []
