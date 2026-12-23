import logging
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from radar.config import Settings
from radar.mcp_server.server import configure_logging, run_server, transport_security_for


@pytest.fixture
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    mcp_level = logging.getLogger("mcp").level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
    logging.getLogger("mcp").setLevel(mcp_level)


def test_configure_logging_writes_to_stderr_only(restore_logging: None) -> None:
    configure_logging("info")
    root = logging.getLogger()
    assert root.level == logging.INFO
    assert root.handlers, "expected a handler"
    for handler in root.handlers:
        assert isinstance(handler, logging.StreamHandler)
        assert handler.stream is sys.stderr
    assert logging.getLogger("mcp").level == logging.WARNING


def test_configure_logging_debug_keeps_sdk_logs(restore_logging: None) -> None:
    logging.getLogger("mcp").setLevel(logging.NOTSET)
    configure_logging("DEBUG")
    assert logging.getLogger("mcp").level == logging.NOTSET


def test_transport_security_only_on_loopback() -> None:
    for host in ("127.0.0.1", "localhost", "::1"):
        settings = transport_security_for(host)
        assert settings is not None
        assert settings.enable_dns_rebinding_protection is True
    assert transport_security_for("0.0.0.0") is None


def test_run_server_rejects_bad_http_address(tmp_path: Path, restore_logging: None) -> None:
    settings = Settings(db_path=tmp_path / "radar.db", log_level="WARNING")
    with pytest.raises(ValueError, match="invalid HTTP address"):
        run_server(settings, http="no-port-here")
