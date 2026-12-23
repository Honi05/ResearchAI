from typing import Any

import pytest
from typer.testing import CliRunner

from radar.cli import app


def test_serve_runs_uvicorn_with_host_and_port(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    import radar.api.app as api_app

    calls: dict[str, Any] = {}
    monkeypatch.setattr(api_app, "create_app", lambda settings: ("APP", settings))
    monkeypatch.setattr(uvicorn, "run", lambda app_obj, **kw: calls.update(app=app_obj, **kw))

    result = CliRunner().invoke(app, ["serve", "--host", "0.0.0.0", "--port", "9001"])

    assert result.exit_code == 0, result.output
    assert calls["host"] == "0.0.0.0"
    assert calls["port"] == 9001
    assert calls["log_level"] == "info"
    assert calls["app"][0] == "APP"
    assert "http://0.0.0.0:9001" in result.output


def test_serve_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    import radar.api.app as api_app

    calls: dict[str, Any] = {}
    monkeypatch.setattr(api_app, "create_app", lambda settings: "APP")
    monkeypatch.setattr(uvicorn, "run", lambda app_obj, **kw: calls.update(kw))
    result = CliRunner().invoke(app, ["serve"])
    assert result.exit_code == 0, result.output
    assert (calls["host"], calls["port"]) == ("127.0.0.1", 8000)


def test_serve_rejects_bad_port() -> None:
    result = CliRunner().invoke(app, ["serve", "--port", "70000"])
    assert result.exit_code != 0
