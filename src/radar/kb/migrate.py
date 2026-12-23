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
