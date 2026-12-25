"""Tests for AST-based inline Python SQLite/SQL DDL extraction."""

from __future__ import annotations

import json
from pathlib import Path

from verispec.ground_truth import GroundTruthGraph, extract_inline_sql_facts
from verispec.schemas import ArtifactBundle


def test_executescript_extracts_tables_constraints_indexes_and_lines() -> None:
    source = """import sqlite3

def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(\"\"\"
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id)
);

CREATE INDEX IF NOT EXISTS idx_orders_user_id ON orders (user_id);
\"\"\")
"""
    facts = extract_inline_sql_facts({"app/db.py": source})
    tables = {f.key: f for f in facts if f.kind == "sql_table"}
    indexes = {f.key: f for f in facts if f.kind == "sql_index"}

    assert set(tables.keys()) == {"users", "orders"}
    assert set(indexes.keys()) == {"idx_orders_user_id"}

    users = tables["users"]
    assert users.file_path == "app/db.py"
    assert users.attributes["primary_keys"] == ["id"]
    assert users.attributes["columns"]["email"]["not_null"] is True
    assert users.attributes["columns"]["email"]["unique"] is True
    assert users.line_start == 5

    orders = tables["orders"]
    assert orders.attributes["foreign_keys"] == [
        {"column": "user_id", "references_table": "users", "references_column": "id"}
    ]
    assert orders.line_start == 11

    idx = indexes["idx_orders_user_id"]
    assert idx.file_path == "app/db.py"
    assert idx.attributes["table"] == "orders"
    assert idx.attributes["columns"] == ["user_id"]
    assert idx.line_start == 17


def test_execute_constant_concat_join_sqlalchemy_text_and_dedupe() -> None:
    source = """import sqlite3
from sqlalchemy import text

INIT_SQL = (
    "CREATE TABLE IF NOT EXISTS sessions ("
    "session_id TEXT PRIMARY KEY, "
    "user_id TEXT NOT NULL)"
)

PARTS_SQL = "\\n".join([
    "CREATE TABLE IF NOT EXISTS tokens (",
    "  token TEXT PRIMARY KEY",
    ");",
])

def setup(conn: sqlite3.Connection) -> None:
    conn.executescript(INIT_SQL)
    conn.execute("CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY)")
    conn.execute(sql="CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY)")
    text("CREATE INDEX idx_events_id ON events (id)")
"""
    facts = extract_inline_sql_facts({"db/init.py": source})
    tables = [f for f in facts if f.kind == "sql_table"]
    indexes = [f for f in facts if f.kind == "sql_index"]

    table_keys = [f.key for f in tables]
    assert table_keys.count("sessions") == 1
    assert set(table_keys) == {"sessions", "tokens", "events"}
    assert [f.key for f in indexes] == ["idx_events_id"]


def test_docstrings_and_comments_are_never_extracted() -> None:
    source = '''"""Module docstring example:
CREATE TABLE fake_module_doc (id INT PRIMARY KEY);
"""

# CREATE TABLE fake_comment_table (id INT PRIMARY KEY);

class Repo:
    """Class docstring: CREATE TABLE fake_class_doc (id INT);"""

    def load(self) -> None:
        """Example usage:
        CREATE TABLE fake_doc_table (id INT);
        CREATE INDEX fake_doc_idx ON fake_doc_table (id);
        """
        return None
'''
    facts = extract_inline_sql_facts({"docs_only.py": source})
    assert facts == []


def test_fstring_dynamic_table_name_skipped_static_kept() -> None:
    source = """def make_tables(conn, tbl_name: str, col_type: str) -> None:
    conn.execute(f"CREATE TABLE {tbl_name} (id INT PRIMARY KEY)")
    conn.execute(f"CREATE TABLE static_items (id {col_type} PRIMARY KEY, name TEXT)")
"""
    facts = extract_inline_sql_facts({"dyn.py": source})
    tables = {f.key: f for f in facts if f.kind == "sql_table"}
    assert list(tables.keys()) == ["static_items"]


def test_prose_error_string_assignment_not_extracted() -> None:
    source = '''
ERROR_MSG = "Failed to CREATE TABLE ghost_users (id INT PRIMARY KEY)"
LOG_FMT = "Unable to run CREATE INDEX idx_ghost ON ghost_users (id)"
VALID_SQL = """
-- schema header comment
CREATE TABLE real_audit (id INTEGER PRIMARY KEY);
"""
'''
    facts = extract_inline_sql_facts({"messages.py": source})
    table_keys = [f.key for f in facts if f.kind == "sql_table"]
    index_keys = [f.key for f in facts if f.kind == "sql_index"]
    assert table_keys == ["real_audit"]
    assert index_keys == []


def test_fstring_dynamic_column_does_not_leak_placeholder() -> None:
    source = """def make_dynamic_col(conn, col: str) -> None:
    conn.execute(f"CREATE TABLE real_items (id INT, {col} TEXT)")
    conn.execute(f"CREATE TABLE pk_items (id INT, {col} INT PRIMARY KEY, UNIQUE ({col}))")
    conn.execute(f"CREATE INDEX idx_real_items ON real_items (id, {col})")
    conn.execute(f"CREATE INDEX idx_only_dyn ON real_items ({col})")
"""
    facts = extract_inline_sql_facts({"dyn_col.py": source})
    tables = {f.key: f for f in facts if f.kind == "sql_table"}
    indexes = {f.key: f for f in facts if f.kind == "sql_index"}

    assert set(tables.keys()) == {"real_items", "pk_items"}
    real_items = tables["real_items"]
    assert real_items.attributes["column_names"] == ["id"]
    assert "__verispec_dyn__" not in real_items.snippet

    pk_items = tables["pk_items"]
    assert pk_items.attributes["column_names"] == ["id"]
    assert pk_items.attributes["primary_keys"] == []
    assert pk_items.attributes["unique_constraints"] == []
    assert "__verispec_dyn__" not in pk_items.snippet

    assert list(indexes.keys()) == ["idx_real_items"]
    assert indexes["idx_real_items"].attributes["columns"] == ["id"]
    assert "__verispec_dyn__" not in indexes["idx_real_items"].snippet


def test_syntax_error_file_is_silently_skipped() -> None:
    source = "def broken(:\n    conn.execute('CREATE TABLE oops (id INT)')"
    assert extract_inline_sql_facts({"broken.py": source}) == []


def test_ground_truth_graph_prefers_schema_sql_and_adds_inline_only() -> None:
    bundle = ArtifactBundle(
        repo_id="dedupe-test",
        sql_ddl="""
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE
);
""",
        python_files={
            "db.py": """
_SCHEMA = \"\"\"
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY,
    action TEXT NOT NULL
);
\"\"\"
def init_db(conn):
    conn.executescript(_SCHEMA)
"""
        },
    )
    graph = GroundTruthGraph(bundle)
    tables = [f for f in graph.facts.values() if f.kind == "sql_table"]
    by_key = {f.key: f for f in tables}

    assert len(tables) == 2
    assert set(by_key.keys()) == {"users", "audit_logs"}
    # schema.sql wins on conflict
    assert by_key["users"].file_path == "schema.sql"
    assert by_key["audit_logs"].file_path == "db.py"


def test_self_extract_verispec_api_store() -> None:
    store_path = Path(__file__).resolve().parents[1] / "src" / "verispec" / "api" / "store.py"
    source = store_path.read_text(encoding="utf-8")
    bundle = ArtifactBundle(
        repo_id="verispec-self",
        sql_ddl="",
        python_files={"src/verispec/api/store.py": source},
    )
    graph = GroundTruthGraph(bundle)
    tables = {f.key for f in graph.facts.values() if f.kind == "sql_table"}
    indexes = {f.key for f in graph.facts.values() if f.kind == "sql_index"}

    expected_tables = {
        "verification_runs",
        "cegis_rounds",
        "organizations",
        "users",
        "org_memberships",
        "sessions",
        "api_keys",
        "github_connections",
        "security_audit_logs",
        "idempotency_keys",
    }
    expected_indexes = {
        "idx_verification_runs_repo_id",
        "idx_verification_runs_created_at",
        "idx_verification_runs_mode",
        "idx_cegis_rounds_run_round",
        "idx_sessions_user_id",
        "idx_api_keys_user_id",
        "idx_audit_logs_created_at",
        "idx_audit_logs_action",
    }
    assert expected_tables.issubset(tables)
    assert expected_indexes.issubset(indexes)


def test_real_repo_bench_inline_extraction() -> None:
    bench_path = Path(__file__).resolve().parents[1] / "data" / "verispec_real_repo_bench.jsonl"
    assert bench_path.exists()
    total_inline_tables = 0
    total_inline_indexes = 0
    repos_with_inline = 0

    for line in bench_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        bundle_data = row.get("bundle", {})
        python_files = bundle_data.get("python_files", {})
        facts = extract_inline_sql_facts(python_files)
        t_count = sum(1 for f in facts if f.kind == "sql_table")
        i_count = sum(1 for f in facts if f.kind == "sql_index")
        if t_count or i_count:
            repos_with_inline += 1
        total_inline_tables += t_count
        total_inline_indexes += i_count

    assert repos_with_inline == 8
    assert total_inline_tables == 24
    assert total_inline_indexes == 14
