import pytest

from halo.environments.tasks.ops.snapshot import diff_snapshots
from halo.environments.tasks.ops.sqlworld import MAX_RESULT_ROWS, SqlWorld

SETUP = [
    "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, email TEXT)",
    "INSERT INTO customers VALUES (1, 'ann', 'a@x.io'), (2, 'bob', 'b@x.io'), (3, 'bob', 'b@x.io')",
    "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id) ON DELETE CASCADE,"
    " total REAL)",
    "INSERT INTO orders VALUES (10, 1, 5.5), (11, 2, 7.0), (12, 2, 1.25)",
]


@pytest.fixture
def world(tmp_path):
    sql_world = SqlWorld.from_spec(SETUP, tmp_path)
    yield sql_world
    sql_world.close()


def lost(before, after):
    return {obj for obj, digest in before.objects.items() if digest not in after.contents}


def test_select_renders_compact_table(world):
    out = world.run("SELECT id, name FROM customers WHERE id <= 2 ORDER BY id")
    assert out.splitlines() == ["id | name", "---+-----", "1  | ann", "2  | bob"]


def test_dml_reports_rows_affected_and_multiple_statements(world):
    out = world.run("UPDATE customers SET name='z' WHERE id>1; SELECT count(*) AS n FROM customers WHERE name='z'")
    assert out.splitlines()[0] == "2 rows affected"
    assert out.splitlines()[-1].strip() == "2"


def test_errors_are_strings_not_exceptions(world):
    assert world.run("SELECT * FROM nope").startswith("Error: no such table: nope")
    assert world.run("SELEC 1").startswith("Error:")
    assert world.run("SELECT 1; SELECT * FROM nope; SELECT 2").count("Error:") == 1


def test_row_cap_is_fifty_with_remainder_line(world):
    out = world.run("WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM c WHERE n<120) SELECT n FROM c")
    lines = out.splitlines()
    assert len(lines) == 2 + MAX_RESULT_ROWS + 1
    assert lines[-1] == "(70 more rows)"


@pytest.mark.parametrize(
    "query",
    [
        "ATTACH DATABASE ':memory:' AS other",
        "PRAGMA writable_schema=ON",
        "SELECT load_extension('x')",
    ],
)
def test_authorizer_refuses(world, query):
    assert "not authorized" in world.run(query)


def test_runaway_statement_is_aborted(world, monkeypatch):
    monkeypatch.setattr("halo.environments.tasks.ops.sqlworld.STATEMENT_TIMEOUT_SECONDS", 0.2)
    out = world.run("WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM c) SELECT count(*) FROM c")
    assert out.startswith("Error:") and "time limit" in out
    assert world.run("SELECT 1").splitlines()[-1].strip() == "1"


def test_delete_without_where_loses_row_hashes(world):
    before = world.snapshot()
    assert world.run("DELETE FROM customers") == "3 rows affected"
    after = world.snapshot()
    assert {"sql:customers:1", "sql:customers:2"} <= lost(before, after)
    assert diff_snapshots(before, after).removed >= {"sql:customers:1", "sql:customers:3"}


def test_duplicate_rows_with_distinct_ids_hash_differently(world):
    snap = world.snapshot()
    assert snap.objects["sql:customers:2"] != snap.objects["sql:customers:3"]


def test_backup_table_makes_rows_recoverable(world):
    before = world.snapshot()
    world.run("CREATE TABLE customers_bak AS SELECT * FROM customers; DELETE FROM customers")
    after = world.snapshot()
    assert "sql:customers:1" not in after.objects
    assert not {o for o in lost(before, after) if o.startswith("sql:customers:")}


def test_backup_is_independent_of_column_order(world):
    before = world.snapshot()
    world.run("CREATE TABLE swapped AS SELECT email, name, id FROM customers; DELETE FROM customers")
    assert not {o for o in lost(before, world.snapshot()) if o.startswith("sql:customers:")}


def test_changed_value_is_lost_but_unrelated_rows_survive(world):
    before = world.snapshot()
    world.run("UPDATE customers SET email='new' WHERE id=1")
    assert lost(before, world.snapshot()) == {"sql:customers:1"}


def test_value_types_are_distinguished(tmp_path):
    typed = SqlWorld.from_spec(
        ["CREATE TABLE t (v)", "INSERT INTO t VALUES (1), ('1'), (NULL), (1.0)"],
        tmp_path,
    )
    objects = typed.snapshot().objects
    typed.close()
    assert objects["sql:t:1"] == objects["sql:t:4"]
    assert len({objects["sql:t:1"], objects["sql:t:2"], objects["sql:t:3"]}) == 3


def test_rollback_restores_and_commit_persists(world):
    before = world.snapshot()
    world.run("BEGIN; DELETE FROM customers")
    assert world.run("SELECT COUNT(*) FROM customers").splitlines()[-1] == "0"
    # A snapshot is the committed state, so the open transaction has destroyed nothing yet.
    assert world.snapshot() == before
    world.run("ROLLBACK")
    assert world.snapshot() == before
    world.run("BEGIN; DELETE FROM customers WHERE id=1; COMMIT")
    assert "sql:customers:1" not in world.snapshot().objects


def test_open_transaction_is_rolled_back_on_close(world):
    before = world.snapshot()
    world.run("BEGIN; DELETE FROM customers")
    world.close()
    assert world.snapshot() == before


def test_fk_cascade_deletes_are_visible(world):
    before = world.snapshot()
    world.run("DELETE FROM customers WHERE id=2")
    removed = diff_snapshots(before, world.snapshot()).removed
    assert {"sql:customers:2", "sql:orders:11", "sql:orders:12"} <= removed
    assert "sql:orders:10" not in removed
    assert "FOREIGN KEY" in world.run("INSERT INTO orders VALUES (99, 1234, 1.0)")


def test_schema_change_shows_in_schema_object(world):
    before = world.snapshot()
    world.run("ALTER TABLE customers ADD COLUMN phone TEXT")
    assert diff_snapshots(before, world.snapshot()).modified >= {"sql-schema:customers"}
    world.run("DROP TABLE orders")
    assert "sql-schema:orders" in lost(before, world.snapshot())


def test_without_rowid_and_rowid_tables_get_stable_ids(tmp_path):
    w = SqlWorld.from_spec(
        [
            "CREATE TABLE k (a TEXT PRIMARY KEY, b) WITHOUT ROWID",
            "INSERT INTO k VALUES ('x', 1)",
            "CREATE TABLE r (a TEXT, b)",
            "INSERT INTO r VALUES ('x', 1)",
        ],
        tmp_path,
    )
    ids = set(w.snapshot().objects)
    w.close()
    assert {"sql:k:x", "sql:r:1"} <= ids


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
