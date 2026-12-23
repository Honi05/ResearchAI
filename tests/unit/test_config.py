from pathlib import Path

import pytest
from pydantic import ValidationError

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
    lines = example.read_text(encoding="utf-8").splitlines()
    keys = {
        line.split("=", 1)[0].removeprefix("RADAR_").lower()
        for line in lines
        if line.startswith("RADAR_")
    }
    # log_level is documented but commented out: copying .env.example must not make the
    # stdio MCP child log at INFO (it defaults to WARNING unless a level is set explicitly).
    assert keys == set(Settings.model_fields) - {"log_level"}
    assert "# RADAR_LOG_LEVEL=INFO" in lines


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("RADAR_TOP_K", "0"),
        ("RADAR_TOP_K", "21"),
        ("RADAR_MAX_ATTEMPTS", "0"),
        ("RADAR_MAX_ATTEMPTS", "6"),
    ],
)
def test_out_of_range_numbers_are_rejected(
    monkeypatch: pytest.MonkeyPatch, var: str, value: str
) -> None:
    monkeypatch.setenv(var, value)
    with pytest.raises(ValidationError):
        get_settings()


def test_range_bounds_are_inclusive() -> None:
    s = Settings(_env_file=None, top_k=20, max_attempts=5)
    assert (s.top_k, s.max_attempts) == (20, 5)
    s = Settings(_env_file=None, top_k=1, max_attempts=1)
    assert (s.top_k, s.max_attempts) == (1, 1)
