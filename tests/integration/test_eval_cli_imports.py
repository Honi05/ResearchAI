from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from radar.cli import app


def test_import_radar_cli_stays_light() -> None:
    code = (
        "import sys, radar.cli; "
        "bad = [m for m in ('langgraph', 'langchain_core') if m in sys.modules]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_compare_bad_report_fails_cleanly(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    result = CliRunner().invoke(app, ["eval", "compare", str(bad)])
    assert result.exit_code == 1 and "error:" in result.output
