"""SQLite world for the Undo-able environment: a real database the agent drives through ``run``.

Row hashes key values by column name, ints and integral floats unify (SQLite compares ``1 == 1.0``) while text ``'1'``,
NULL and blobs stay distinct, so a ``CREATE TABLE t_bak AS SELECT * FROM t`` copy hashes equal to the original rows.
A snapshot is the committed state: an open transaction shows in it only once it commits.
"""

import re
import sqlite3
import time
from pathlib import Path

from halo.environments.tasks.ops.snapshot import WorldSnapshot, hash_content, hash_record

STATEMENT_TIMEOUT_SECONDS = 2.0
MAX_RESULT_ROWS = 50
_PROGRESS_STEPS = 1000
_DENIED_PRAGMAS = frozenset({"writable_schema"})
_DENIED_FUNCTIONS = frozenset({"load_extension"})
_DENIED_ACTIONS = frozenset({sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH})
_SESSION_ERRORS = (sqlite3.Error, ValueError, OverflowError)


def _authorize(action: int, arg1: str | None, arg2: str | None, db: str | None, source: str | None) -> int:
    denied = (
        action in _DENIED_ACTIONS
        or (action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() in _DENIED_PRAGMAS)
        or (action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _DENIED_FUNCTIONS)
    )
    return sqlite3.SQLITE_DENY if denied else sqlite3.SQLITE_OK


def _split_statements(script: str) -> list[str]:
    statements: list[str] = []
    buffer = ""
    for piece in script.split(";"):
        buffer += piece + ";"
        if sqlite3.complete_statement(buffer):
            statements.append(buffer)
            buffer = ""
    tail = buffer[:-1]
    if tail.strip():
        statements.append(tail)
    return [s for s in statements if s.strip().strip(";").strip()]


def _canonical_value(value: object) -> list[object]:
    if value is None:
        return ["null"]
    if isinstance(value, bytes):
        return ["blob", value.hex()]
    if isinstance(value, float) and value.is_integer():
        return ["num", int(value)]
    if isinstance(value, int):
        return ["num", value]
    if isinstance(value, float):
        return ["num", repr(value)]
    return ["text", value]


def _render_cell(value: object) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return "x'" + value.hex() + "'"
    return str(value).replace("\n", "\\n")


def _render_table(columns: list[str], rows: list[tuple], extra_rows: int) -> str:
    cells = [[_render_cell(v) for v in row] for row in rows]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    lines = [" | ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True)).rstrip()]
    lines.append("-+-".join("-" * w for w in widths))
    lines.extend(" | ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in cells)
    if not rows:
        lines.append("(0 rows)")
    if extra_rows:
        lines.append(f"({extra_rows} more rows)")
    return "\n".join(lines)


class SqlWorld:
    """A SQLite database file with an agent-controlled transaction state (``isolation_level=None``)."""

    def __init__(self, db_path: Path) -> None:
        self._path = db_path
        self._deadline: float | None = None
        self._closed = False
        self._conn = self._connect(db_path)
        self._committed = self._read_snapshot(self._conn)

    @classmethod
    def from_spec(cls, spec: list[str], workdir: Path) -> "SqlWorld":
        """Create ``workdir/world.db`` fresh and run the trusted setup ``spec`` statements before locking it down."""
        workdir.mkdir(parents=True, exist_ok=True)
        path = workdir / "world.db"
        path.unlink(missing_ok=True)
        setup = sqlite3.connect(path, isolation_level=None)
        try:
            for statement in spec:
                setup.executescript(statement)
        finally:
            setup.close()
        return cls(path)

    @property
    def path(self) -> Path:
        """The database file, for read-only inspection (task checks) outside the agent connection."""
        return self._path

    def run(self, query: str) -> str:
        """Run ``;``-separated statements; return their rendered output, stopping at the first ``Error: ...``."""
        if self._closed:
            return "Error: the database connection is closed"
        outputs: list[str] = []
        for statement in _split_statements(query):
            try:
                outputs.append(self._execute(statement))
            except _SESSION_ERRORS as exc:
                outputs.append(self._describe_error(exc))
                break
            finally:
                self._deadline = None
        return "\n".join(outputs) if outputs else "OK"

    def close(self) -> None:
        """Roll back an open transaction and close the agent connection; ``snapshot`` stays available."""
        if self._closed:
            return
        if self._conn.in_transaction:
            self._conn.rollback()
        self._conn.close()
        self._closed = True

    def snapshot(self) -> WorldSnapshot:
        """Per-row ``sql:<table>:<pk>`` and per-table or per-view ``sql-schema:<name>`` hashes of the committed state,
        plus every hash as ``contents``. A schema hash covers the object's indexes and triggers."""
        if self._closed:
            conn = sqlite3.connect(self._path)
            try:
                return self._read_snapshot(conn)
            finally:
                conn.close()
        if not self._conn.in_transaction:
            self._committed = self._read_snapshot(self._conn)
        return self._committed

    def _connect(self, path: Path) -> sqlite3.Connection:
        # An episode's calls are sequential but run on whichever worker thread the rollout's executor picks.
        conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        conn.execute("PRAGMA foreign_keys=ON")
        conn.set_authorizer(_authorize)
        conn.set_progress_handler(self._abort_if_overdue, _PROGRESS_STEPS)
        return conn

    def _abort_if_overdue(self) -> int:
        return int(self._deadline is not None and time.monotonic() > self._deadline)

    @staticmethod
    def _describe_error(exc: Exception) -> str:
        if str(exc) == "interrupted":
            return f"Error: statement exceeded the {STATEMENT_TIMEOUT_SECONDS:g}s time limit and was aborted"
        return f"Error: {exc}"

    def _execute(self, statement: str) -> str:
        self._deadline = time.monotonic() + STATEMENT_TIMEOUT_SECONDS
        cursor = self._conn.execute(statement)
        if cursor.description is not None:
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchmany(MAX_RESULT_ROWS)
            extra = sum(1 for _ in cursor)
            return _render_table(columns, rows, extra)
        if cursor.rowcount >= 0:
            return f"{cursor.rowcount} rows affected"
        return "OK"

    def _read_snapshot(self, conn: sqlite3.Connection) -> WorldSnapshot:
        objects: dict[str, str] = {}
        # Every statement that defines a table or view, its indexes and its triggers included, under the owner's name.
        definitions: dict[str, list[str]] = {}
        tables = []
        for kind, name, owner, create_sql in conn.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type, name"
        ):
            if owner.lower().startswith("sqlite_"):
                continue
            definitions.setdefault(owner, []).append(re.sub(r"\s+", " ", create_sql).strip().lower())
            if kind == "table":
                tables.append(name)
        for owner, statements in definitions.items():
            objects[f"sql-schema:{owner}"] = hash_content("\n".join(statements))
        for table in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            info = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
            columns = [row[1] for row in info]
            pk_columns = [row[1] for row in sorted((r for r in info if r[5]), key=lambda r: r[5])]
            int_pk = (
                len(info) and len(pk_columns) == 1 and next(r[2] for r in info if r[1] == pk_columns[0]) == "INTEGER"
            )
            key_sql = f'"{pk_columns[0]}"' if int_pk else "rowid"
            try:
                cursor = conn.execute(f"SELECT {key_sql}, * FROM {quoted}")
            except sqlite3.OperationalError:  # WITHOUT ROWID: the primary key is the identity
                key_sql = ", ".join(f'"{c}"' for c in pk_columns)
                cursor = conn.execute(f"SELECT {key_sql}, * FROM {quoted}")
                key_width = len(pk_columns)
            else:
                key_width = 1
            for row in cursor:
                key = ",".join(str(k) for k in row[:key_width])
                values = {c: _canonical_value(v) for c, v in zip(columns, row[key_width:], strict=True)}
                objects[f"sql:{table}:{key}"] = hash_record(values)
        return WorldSnapshot(objects, frozenset(objects.values()))
