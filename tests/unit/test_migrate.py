import sqlite3
from collections.abc import Iterator

import pytest

from radar.kb.migrate import Migration, apply_migrations, current_version, load_migrations


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    c = sqlite3.connect(":memory:", isolation_level=None)
    yield c
    c.close()


def _tables(c: sqlite3.Connection) -> set[str]:
    rows = c.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {r[0] for r in rows}


def _columns(c: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in c.execute(f"PRAGMA table_info({table})").fetchall()}


def test_packaged_migrations_are_discovered() -> None:
    migrations = load_migrations()
    assert [m.version for m in migrations][:1] == [1]
    assert migrations[0].name == "init"
    assert "CREATE TABLE" in migrations[0].sql


def test_fresh_database_gets_full_schema(conn: sqlite3.Connection) -> None:
    assert current_version(conn) == 0
    assert apply_migrations(conn) == 1
    assert current_version(conn) == 1
    assert {
        "papers",
        "terms",
        "postings",
        "doc_stats",
        "kb_meta",
        "runs",
        "node_timings",
        "eval_results",
    } <= _tables(conn)


def test_runs_table_has_contract_deviation_columns(conn: sqlite3.Connection) -> None:
    apply_migrations(conn)
    assert {"flagged_citations", "intent", "error"} <= _columns(conn, "runs")


def test_reapplying_is_a_noop(conn: sqlite3.Connection) -> None:
    apply_migrations(conn)
    conn.execute("INSERT INTO kb_meta(key, value) VALUES ('marker', 'x')")
    assert apply_migrations(conn) == 1
    assert conn.execute("SELECT value FROM kb_meta WHERE key = 'marker'").fetchone() == ("x",)


def test_new_migration_applied_on_top(conn: sqlite3.Connection) -> None:
    base = load_migrations()
    extra = Migration(version=2, name="add_t", sql="CREATE TABLE t (x INTEGER);")
    apply_migrations(conn, base)
    assert apply_migrations(conn, [*base, extra]) == 2
    assert "t" in _tables(conn)


def test_failing_migration_rolls_back_and_keeps_version(conn: sqlite3.Connection) -> None:
    base = load_migrations()
    apply_migrations(conn, base)
    broken = Migration(version=2, name="broken", sql="CREATE TABLE half (x INTEGER); NOT SQL;")
    with pytest.raises(sqlite3.Error):
        apply_migrations(conn, [*base, broken])
    assert current_version(conn) == 1
    assert "half" not in _tables(conn)
    assert not conn.in_transaction


def test_database_newer_than_code_is_rejected(conn: sqlite3.Connection) -> None:
    apply_migrations(conn)
    conn.execute("UPDATE kb_meta SET value = '99' WHERE key = 'schema_version'")
    with pytest.raises(RuntimeError, match="newer"):
        apply_migrations(conn)
