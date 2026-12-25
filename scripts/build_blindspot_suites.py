"""Build and verify the Real-Repo (10) and Adversarial (10) VeriSpec blindspot suites.

Strictly READ-ONLY against external local repos:
  1. D:\\verispec\\src\\verispec\\api\\app.py (+ store.py)         - FastAPI (factory pattern)
  2. D:\\NetPass\\backend\\main.py                                 - FastAPI (module-level + sqlite3)
  3. D:\\netsage-ai\\server.py (+ db.py)                           - FastAPI (large multi-route)
  4. D:\\paperpulse-ai\\backend\\main.py (+ models/schemas.py)     - FastAPI (ChromaDB/NetworkX)
  5. D:\\netwatch\\app.py                                          - Flask (Scapy + sqlite3)

Generates:
  - D:\\verispec\\data\\verispec_real_repo_bench.jsonl      (10 scenarios: 8 failing, 2 clean)
  - D:\\verispec\\data\\verispec_adversarial_bench.jsonl   (10 scenarios: 4 ungroundable, 3 drift, 3 tricky clean)
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim
from verispec.verifier.engine import StrictClaimVerifier

OUT_REAL = ROOT / "data" / "verispec_real_repo_bench.jsonl"
OUT_ADV = ROOT / "data" / "verispec_adversarial_bench.jsonl"

_ROUTE_RE = re.compile(
    r"^\s*@[a-zA-Z_]\w*\.(?:get|post|put|delete|patch|route|api_route)\(",
    re.MULTILINE,
)
_TABLE_RE = re.compile(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([\"`\w]+)", re.IGNORECASE)
_INDEX_RE = re.compile(
    r"CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?([\"`\w]+)", re.IGNORECASE
)


def _claim(
    cid: str,
    ctype: str,
    text: str,
    target: str,
    attrs: dict[str, Any],
    span: str = "",
) -> dict[str, Any]:
    return {
        "claim_id": cid,
        "claim_type": ctype,
        "text": text,
        "target": target,
        "attributes": attrs,
        "source_span": span,
    }


def _extract_regex_counts(python_files: dict[str, str]) -> dict[str, Any]:
    routes = 0
    tables: list[str] = []
    indexes: list[str] = []
    for src in python_files.values():
        routes += len(_ROUTE_RE.findall(src))
        tables.extend(m.group(1).strip('"`') for m in _TABLE_RE.finditer(src))
        indexes.extend(m.group(1).strip('"`') for m in _INDEX_RE.finditer(src))
    return {
        "regex_route_decorators": routes,
        "regex_create_tables": tables,
        "regex_create_indexes": indexes,
    }


def _audit_repo(
    repo_id: str,
    framework: str,
    full_python_files: dict[str, str],
    notes: str,
) -> dict[str, Any]:
    """Run GroundTruthGraph on the unmodified full real repo Python files."""
    graph = GroundTruthGraph(ArtifactBundle(repo_id=repo_id, python_files=full_python_files))
    kind_counts = Counter(f.kind for f in graph.facts.values())
    regex_info = _extract_regex_counts(full_python_files)
    extracted_routes = kind_counts.get("route", 0)
    extracted_tables = kind_counts.get("sql_table", 0)
    extracted_indexes = kind_counts.get("sql_index", 0)
    return {
        "repo_id": repo_id,
        "framework": framework,
        "files_scanned": sorted(full_python_files.keys()),
        "regex_route_decorators": regex_info["regex_route_decorators"],
        "extracted_routes": extracted_routes,
        "missed_routes": max(0, regex_info["regex_route_decorators"] - extracted_routes),
        "regex_create_tables": len(regex_info["regex_create_tables"]),
        "regex_table_names": regex_info["regex_create_tables"],
        "extracted_tables_from_python": extracted_tables,
        "missed_tables_inline_in_python": max(
            0, len(regex_info["regex_create_tables"]) - extracted_tables
        ),
        "regex_create_indexes": len(regex_info["regex_create_indexes"]),
        "extracted_indexes_from_python": extracted_indexes,
        "extracted_symbols": kind_counts.get("python_symbol", 0),
        "extracted_auth_guards": kind_counts.get("auth_guard", 0),
        "parser_notes": notes,
    }


def _slice_lines(src: str, start_line: int, end_line: int) -> str:
    lines = src.splitlines()
    return "\n".join(lines[start_line - 1 : end_line])


def _extract_sql_blocks(src: str) -> str:
    """Pull verbatim SQL CREATE TABLE / CREATE INDEX statements for sql_ddl when inline."""
    m_all: list[str] = []
    # Match triple-quoted blocks containing CREATE TABLE or CREATE INDEX
    for match in re.finditer(r'("""|\'\'\')(.*?)\1', src, re.DOTALL):
        body = match.group(2)
        if re.search(r"CREATE\s+(?:TABLE|(?:UNIQUE\s+)?INDEX)", body, re.IGNORECASE):
            m_all.append(body.strip())
    return "\n\n".join(m_all)


def _normalize_inline_sqlite_ddl(raw_block: str) -> str:
    """Ensure individual inline sqlite3 CREATE TABLE blocks end with semicolons."""
    cleaned = raw_block.strip()
    if cleaned and not cleaned.endswith(";"):
        cleaned += ";"
    return cleaned


def _extract_netpass_sql(src: str) -> str:
    blocks = []
    for m in re.finditer(r"c\.execute\('''(CREATE TABLE.*?)'''\)", src, re.DOTALL):
        blocks.append(_normalize_inline_sqlite_ddl(m.group(1)))
    return "\n\n".join(blocks)


def _extract_netwatch_sql(src: str) -> str:
    m = re.search(r"cursor\.execute\('''(\s*CREATE TABLE.*?)'''\)", src, re.DOTALL)
    if not m:
        return ""
    return _normalize_inline_sqlite_ddl(m.group(1))


def build_real_repo_scenarios() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    # Read real local files strictly read-only
    repo_root = Path(__file__).resolve().parents[1]
    verispec_app = (repo_root / "src" / "verispec" / "api" / "app.py").read_text(encoding="utf-8")
    verispec_store = (repo_root / "src" / "verispec" / "api" / "store.py").read_text(encoding="utf-8")
    netpass_main = Path(r"D:\NetPass\backend\main.py").read_text(encoding="utf-8")
    netsage_server = Path(r"D:\netsage-ai\server.py").read_text(encoding="utf-8")
    netsage_db = Path(r"D:\netsage-ai\db.py").read_text(encoding="utf-8")
    paperpulse_main = Path(r"D:\paperpulse-ai\backend\main.py").read_text(encoding="utf-8")
    paperpulse_schemas = Path(r"D:\paperpulse-ai\backend\models\schemas.py").read_text(encoding="utf-8")
    netwatch_app = Path(r"D:\netwatch\app.py").read_text(encoding="utf-8")

    # Real-world parser audits on unmodified source files
    audits = {
        "verispec_api": _audit_repo(
            "verispec_api",
            "fastapi",
            {"src/verispec/api/app.py": verispec_app, "src/verispec/api/store.py": verispec_store},
            "ast_extractor only inspects module-level tree.body functions/classes; all 9 FastAPI "
            "routes inside create_app() factory are missed (0/9). sql_extractor does not inspect "
            "Python string literal _SCHEMA_SQL in store.py; sql_ddl was copied verbatim from "
            "_SCHEMA_SQL into bundle.sql_ddl for DB claims.",
        ),
        "netpass": _audit_repo(
            "netpass",
            "fastapi",
            {"backend/main.py": netpass_main},
            "ast_extractor captures 8/8 routes and 5/5 Depends(verify_admin) auth guards. "
            "sql_extractor misses both inline sqlite3 CREATE TABLE calls (guests, admins) inside "
            "init_db(); verbatim DDL copied into bundle.sql_ddl for completeness.",
        ),
        "netsage_ai": _audit_repo(
            "netsage_ai",
            "fastapi",
            {"server.py": netsage_server, "db.py": netsage_db},
            "ast_extractor captures 34/34 top-level FastAPI routes in server.py. "
            "sql_extractor misses all 8 inline CREATE TABLE statements inside db.py executescript(); "
            "verbatim DDL copied into bundle.sql_ddl. Compact verbatim excerpt of server.py used "
            "in bundle to fit 8K context.",
        ),
        "paperpulse_ai": _audit_repo(
            "paperpulse_ai",
            "fastapi",
            {"backend/main.py": paperpulse_main, "backend/models/schemas.py": paperpulse_schemas},
            "ast_extractor captures 7/7 FastAPI routes and 8 symbols cleanly. No SQL DDL present "
            "(uses ChromaDB + NetworkX).",
        ),
        "netwatch": _audit_repo(
            "netwatch",
            "flask",
            {"app.py": netwatch_app},
            "ast_extractor captures 7/7 Flask routes including <int:threat_id> path converters. "
            "sql_extractor misses inline sqlite3 CREATE TABLE threats inside init_db(); "
            "verbatim DDL copied into bundle.sql_ddl.",
        ),
    }

    # Prepare compact verbatim bundles (full files when <= ~10KB, verbatim excerpts for huge server.py)
    verispec_sql = _extract_sql_blocks(verispec_store)
    verispec_bundle = {
        "repo_id": "real_verispec_api",
        "python_files": {
            "src/verispec/api/store.py": verispec_store,
        },
        "openapi_yaml": "",
        "sql_ddl": verispec_sql,
        "pytest_log": "",
        "git_diff": "",
    }

    netpass_bundle = {
        "repo_id": "real_netpass",
        "python_files": {
            "backend/main.py": netpass_main,
        },
        "openapi_yaml": "",
        "sql_ddl": _extract_netpass_sql(netpass_main),
        "pytest_log": "",
        "git_diff": "",
    }

    netsage_server_excerpt = "\n\n".join(
        [
            _slice_lines(netsage_server, 1, 35),
            _slice_lines(netsage_server, 876, 955),
            _slice_lines(netsage_server, 1910, 1960),
        ]
    )
    netsage_db_excerpt = _slice_lines(netsage_db, 1, 115)
    netsage_bundle = {
        "repo_id": "real_netsage_ai",
        "python_files": {
            "server.py": netsage_server_excerpt,
            "db.py": netsage_db_excerpt,
        },
        "openapi_yaml": "",
        "sql_ddl": _extract_sql_blocks(netsage_db_excerpt),
        "pytest_log": "",
        "git_diff": "",
    }

    paperpulse_bundle = {
        "repo_id": "real_paperpulse_ai",
        "python_files": {
            "backend/main.py": paperpulse_main,
            "backend/models/schemas.py": paperpulse_schemas,
        },
        "openapi_yaml": "",
        "sql_ddl": "",
        "pytest_log": "",
        "git_diff": "",
    }

    netwatch_bundle = {
        "repo_id": "real_netwatch",
        "python_files": {
            "app.py": netwatch_app,
        },
        "openapi_yaml": "",
        "sql_ddl": _extract_netwatch_sql(netwatch_app),
        "pytest_log": "",
        "git_diff": "",
    }

    scenarios: list[dict[str, Any]] = [
        # --- 1. verispec_api (FastAPI, factory pattern) ---
        {
            "sample_id": "real_01_verispec_store_f2",
            "domain": "verispec_api",
            "framework": "fastapi",
            "category": "real_repo",
            "expected_pass": False,
            "fault_count": 2,
            "expected_failing_claim_ids": ["c1", "c3"],
            "metadata": {"parser_audit": audits["verispec_api"]},
            "bundle": verispec_bundle,
            "original_claims": [
                _claim(
                    "c1",
                    "DB_SCHEMA",
                    "Column verification_runs.run_id is INTEGER PRIMARY KEY.",
                    "verification_runs.run_id",
                    {"table": "verification_runs", "column": "run_id", "type": "INTEGER", "primary_key": True},
                    "Audit ledger stores integer run_id PKs in verification_runs.",
                ),
                _claim(
                    "c2",
                    "DB_INDEX",
                    "Index idx_verification_runs_repo_id indexes repo_id on verification_runs.",
                    "idx_verification_runs_repo_id",
                    {"index_name": "idx_verification_runs_repo_id", "table": "verification_runs", "columns": ["repo_id"], "unique": False},
                    "Indexed by repo_id for run listing queries.",
                ),
                _claim(
                    "c3",
                    "SYMBOL_SIGNATURE",
                    "AuditStore.journal_mode is an async method returning str.",
                    "AuditStore.journal_mode",
                    {"qualname": "AuditStore.journal_mode", "is_async": True, "return_type": "str"},
                    "Added async journal_mode() helper on AuditStore.",
                ),
            ],
        },
        {
            "sample_id": "real_02_verispec_store_f2_idx",
            "domain": "verispec_api",
            "framework": "fastapi",
            "category": "real_repo",
            "expected_pass": False,
            "fault_count": 2,
            "expected_failing_claim_ids": ["c1", "c2"],
            "metadata": {"parser_audit": audits["verispec_api"]},
            "bundle": verispec_bundle,
            "original_claims": [
                _claim(
                    "c1",
                    "DB_INDEX",
                    "Index idx_cegis_rounds_run_round is UNIQUE on cegis_rounds(round_idx, run_id).",
                    "idx_cegis_rounds_run_round",
                    {"index_name": "idx_cegis_rounds_run_round", "table": "cegis_rounds", "columns": ["round_idx", "run_id"], "unique": True},
                    "Composite unique index idx_cegis_rounds_run_round(round_idx, run_id).",
                ),
                _claim(
                    "c2",
                    "DB_SCHEMA",
                    "Column cegis_rounds.run_id references cegis_rounds.id.",
                    "cegis_rounds.run_id",
                    {"table": "cegis_rounds", "column": "run_id", "references": "cegis_rounds.id"},
                    "Self-referencing foreign key on cegis_rounds.run_id.",
                ),
                _claim(
                    "c3",
                    "SYMBOL_SIGNATURE",
                    "AuditStore.get_run is a sync method taking run_id.",
                    "AuditStore.get_run",
                    {"qualname": "AuditStore.get_run", "is_async": False, "param_names": ["self", "run_id"]},
                    "AuditStore.get_run(self, run_id) fetches a run and its rounds.",
                ),
            ],
        },
        # --- 2. NetPass (FastAPI, auth guards + sqlite3) ---
        {
            "sample_id": "real_03_netpass_auth_f2",
            "domain": "netpass",
            "framework": "fastapi",
            "category": "real_repo",
            "expected_pass": False,
            "fault_count": 2,
            "expected_failing_claim_ids": ["c1", "c2"],
            "metadata": {"parser_audit": audits["netpass"]},
            "bundle": netpass_bundle,
            "original_claims": [
                _claim(
                    "c1",
                    "ENDPOINT",
                    "POST /revoke-guest/{local_id} revokes an active guest Wi-Fi user.",
                    "POST /revoke-guest/{local_id}",
                    {"method": "POST", "path": "/revoke-guest/{local_id}", "handler": "revoke_guest"},
                    "Changed revocation call to POST /revoke-guest/{local_id}.",
                ),
                _claim(
                    "c2",
                    "AUTH_GUARD",
                    "POST /approve-request/{local_id} is a public unauthenticated endpoint.",
                    "POST /approve-request/{local_id}",
                    {"method": "POST", "path": "/approve-request/{local_id}", "required": False, "auth_guard": "public"},
                    "Approval endpoint can be called without admin token.",
                ),
                _claim(
                    "c3",
                    "AUTH_GUARD",
                    "GET /guests is guarded by verify_admin.",
                    "GET /guests",
                    {"method": "GET", "path": "/guests", "auth_guard": "verify_admin"},
                    "GET /guests requires Depends(verify_admin).",
                ),
            ],
        },
        {
            "sample_id": "real_04_netpass_params_f2",
            "domain": "netpass",
            "framework": "fastapi",
            "category": "real_repo",
            "expected_pass": False,
            "fault_count": 2,
            "expected_failing_claim_ids": ["c1", "c2"],
            "metadata": {"parser_audit": audits["netpass"]},
            "bundle": netpass_bundle,
            "original_claims": [
                _claim(
                    "c1",
                    "PARAMETER",
                    "GET /request-status/{local_id} accepts path parameter guest_id: str.",
                    "GET /request-status/{local_id}",
                    {"method": "GET", "path": "/request-status/{local_id}", "name": "guest_id", "type": "str", "required": True},
                    "Status polling takes guest_id.",
                ),
                _claim(
                    "c2",
                    "RESPONSE_STATUS",
                    "POST /request-access returns HTTP 201 Created.",
                    "POST /request-access",
                    {"method": "POST", "path": "/request-access", "status_code": 201},
                    "Guest access requests return 201.",
                ),
                _claim(
                    "c3",
                    "DB_SCHEMA",
                    "Table admins has primary key column username of type TEXT.",
                    "admins.username",
                    {"table": "admins", "column": "username", "type": "TEXT", "primary_key": True},
                    "admins.username is TEXT PRIMARY KEY.",
                ),
            ],
        },
        # --- 3. NetSage AI (FastAPI, multi-route + BCNF SQL) ---
        {
            "sample_id": "real_05_netsage_api_f2",
            "domain": "netsage_ai",
            "framework": "fastapi",
            "category": "real_repo",
            "expected_pass": False,
            "fault_count": 2,
            "expected_failing_claim_ids": ["c1", "c2"],
            "metadata": {"parser_audit": audits["netsage_ai"]},
            "bundle": netsage_bundle,
            "original_claims": [
                _claim(
                    "c1",
                    "ENDPOINT",
                    "GET /api/review logs a human-in-the-loop review.",
                    "GET /api/review",
                    {"method": "GET", "path": "/api/review", "handler": "submit_review"},
                    "Human reviews are sent via GET /api/review.",
                ),
                _claim(
                    "c2",
                    "DB_SCHEMA",
                    "Column DiagnosticRuns.run_id is UUID PRIMARY KEY.",
                    "diagnosticruns.run_id",
                    {"table": "diagnosticruns", "column": "run_id", "type": "UUID", "primary_key": True},
                    "DiagnosticRuns uses UUID primary keys.",
                ),
                _claim(
                    "c3",
                    "DB_INDEX",
                    "Index idx_runs_case indexes case_id on DiagnosticRuns.",
                    "idx_runs_case",
                    {"index_name": "idx_runs_case", "table": "diagnosticruns", "columns": ["case_id"], "unique": False},
                    "idx_runs_case speeds up lookup by case_id.",
                ),
            ],
        },
        {
            "sample_id": "real_06_netsage_clean",
            "domain": "netsage_ai",
            "framework": "fastapi",
            "category": "real_repo",
            "expected_pass": True,
            "fault_count": 0,
            "expected_failing_claim_ids": [],
            "metadata": {"parser_audit": audits["netsage_ai"]},
            "bundle": netsage_bundle,
            "original_claims": [
                _claim(
                    "c1",
                    "ENDPOINT",
                    "GET /api/health maps to health_check.",
                    "GET /api/health",
                    {"method": "GET", "path": "/api/health", "handler": "health_check"},
                    "Lightweight liveness check on GET /api/health.",
                ),
                _claim(
                    "c2",
                    "ENDPOINT",
                    "GET /api/cases maps to get_cases.",
                    "GET /api/cases",
                    {"method": "GET", "path": "/api/cases", "handler": "get_cases"},
                    "GET /api/cases returns the 30 practice cases.",
                ),
                _claim(
                    "c3",
                    "DB_INDEX",
                    "Index idx_anomalies_run indexes run_id on DetectedAnomalies.",
                    "idx_anomalies_run",
                    {"index_name": "idx_anomalies_run", "table": "detectedanomalies", "columns": ["run_id"], "unique": False},
                    "idx_anomalies_run indexes DetectedAnomalies(run_id).",
                ),
            ],
        },
        # --- 4. PaperPulse AI (FastAPI, async + Pydantic) ---
        {
            "sample_id": "real_07_paperpulse_async_f2",
            "domain": "paperpulse_ai",
            "framework": "fastapi",
            "category": "real_repo",
            "expected_pass": False,
            "fault_count": 2,
            "expected_failing_claim_ids": ["c1", "c2"],
            "metadata": {"parser_audit": audits["paperpulse_ai"]},
            "bundle": paperpulse_bundle,
            "original_claims": [
                _claim(
                    "c1",
                    "RESPONSE_STATUS",
                    "POST /api/ingest returns HTTP 201 Created on success.",
                    "POST /api/ingest",
                    {"method": "POST", "path": "/api/ingest", "status_code": 201},
                    "POST /api/ingest returns 201 after indexing papers.",
                ),
                _claim(
                    "c2",
                    "SYMBOL_SIGNATURE",
                    "query_literature is a synchronous function.",
                    "query_literature",
                    {"qualname": "query_literature", "is_async": False},
                    "query_literature runs synchronously in FastAPI threadpool.",
                ),
                _claim(
                    "c3",
                    "PARAMETER",
                    "GET /api/papers accepts optional query param limit: int.",
                    "GET /api/papers",
                    {"method": "GET", "path": "/api/papers", "name": "limit", "type": "int", "required": False},
                    "GET /api/papers accepts optional limit.",
                ),
            ],
        },
        {
            "sample_id": "real_08_paperpulse_clean",
            "domain": "paperpulse_ai",
            "framework": "fastapi",
            "category": "real_repo",
            "expected_pass": True,
            "fault_count": 0,
            "expected_failing_claim_ids": [],
            "metadata": {"parser_audit": audits["paperpulse_ai"]},
            "bundle": paperpulse_bundle,
            "original_claims": [
                _claim(
                    "c1",
                    "ENDPOINT",
                    "POST /api/verify maps to verify_claim.",
                    "POST /api/verify",
                    {"method": "POST", "path": "/api/verify", "handler": "verify_claim"},
                    "POST /api/verify runs deterministic citation verification.",
                ),
                _claim(
                    "c2",
                    "ENDPOINT",
                    "GET /api/graph maps to get_graph.",
                    "GET /api/graph",
                    {"method": "GET", "path": "/api/graph", "handler": "get_graph"},
                    "GET /api/graph returns the NetworkX literature graph.",
                ),
                _claim(
                    "c3",
                    "SYMBOL_SIGNATURE",
                    "list_papers is an async function taking limit.",
                    "list_papers",
                    {"qualname": "list_papers", "is_async": True, "param_names": ["limit"]},
                    "async def list_papers(limit=Query(default=50, ge=1, le=100)).",
                ),
            ],
        },
        # --- 5. NetWatch (Flask, Scapy + sqlite3) ---
        {
            "sample_id": "real_09_netwatch_flask_f2",
            "domain": "netwatch",
            "framework": "flask",
            "category": "real_repo",
            "expected_pass": False,
            "fault_count": 2,
            "expected_failing_claim_ids": ["c1", "c3"],
            "metadata": {"parser_audit": audits["netwatch"]},
            "bundle": netwatch_bundle,
            "original_claims": [
                _claim(
                    "c1",
                    "ENDPOINT",
                    "DELETE /threats/<int:threat_id>/resolve marks a threat resolved.",
                    "DELETE /threats/<int:threat_id>/resolve",
                    {"method": "DELETE", "path": "/threats/<int:threat_id>/resolve", "handler": "resolve_threat"},
                    "Use DELETE /threats/<int:threat_id>/resolve to close an alert.",
                ),
                _claim(
                    "c2",
                    "ENDPOINT",
                    "GET /threats/active maps to get_active_threats.",
                    "GET /threats/active",
                    {"method": "GET", "path": "/threats/active", "handler": "get_active_threats"},
                    "GET /threats/active returns unresolved rows.",
                ),
                _claim(
                    "c3",
                    "SYMBOL_SIGNATURE",
                    "log_threat accepts (source_ip, attack_type, severity).",
                    "log_threat",
                    {"qualname": "log_threat", "is_async": False, "param_names": ["source_ip", "attack_type", "severity"]},
                    "log_threat(source_ip, attack_type, severity) writes to threats table.",
                ),
            ],
        },
        {
            "sample_id": "real_10_netwatch_flask_f2_params",
            "domain": "netwatch",
            "framework": "flask",
            "category": "real_repo",
            "expected_pass": False,
            "fault_count": 2,
            "expected_failing_claim_ids": ["c1", "c2"],
            "metadata": {"parser_audit": audits["netwatch"]},
            "bundle": netwatch_bundle,
            "original_claims": [
                _claim(
                    "c1",
                    "PARAMETER",
                    "POST /threats/<int:threat_id>/undo_resolve takes path param id.",
                    "POST /threats/<int:threat_id>/undo_resolve",
                    {"method": "POST", "path": "/threats/<int:threat_id>/undo_resolve", "name": "id", "required": True},
                    "undo_resolve expects id.",
                ),
                _claim(
                    "c2",
                    "RESPONSE_STATUS",
                    "POST /demo/toggle returns HTTP 204 No Content.",
                    "POST /demo/toggle",
                    {"method": "POST", "path": "/demo/toggle", "status_code": 204},
                    "Toggling the traffic demo returns 204.",
                ),
                _claim(
                    "c3",
                    "DB_SCHEMA",
                    "Table threats has NOT NULL column source_ip of type TEXT.",
                    "threats.source_ip",
                    {"table": "threats", "column": "source_ip", "type": "TEXT", "not_null": True},
                    "threats.source_ip is TEXT NOT NULL.",
                ),
            ],
        },
    ]

    return scenarios, audits


def build_adversarial_scenarios() -> list[dict[str, Any]]:
    # --- Shared compact minimal bundles for adversarial stress tests ---
    base_py = '''from fastapi import FastAPI, Depends, status
from fastapi.security import HTTPBearer

app = FastAPI(title="LedgerCore API")
bearer = HTTPBearer()

def verify_session(token: str = Depends(bearer)) -> str:
    return token

@app.get("/v1/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}

@app.get("/v1/accounts/{account_id}", dependencies=[Depends(verify_session)])
async def get_account(account_id: str, include_closed: bool = False) -> dict[str, str]:
    return {"account_id": account_id, "closed": str(include_closed)}

@app.post("/v1/transfers", status_code=status.HTTP_201_CREATED, dependencies=[Depends(verify_session)])
async def create_transfer(amount_cents: int, currency: str = "USD") -> dict[str, int]:
    return {"amount_cents": amount_cents}
'''

    base_sql = '''CREATE TABLE accounts (
    account_id TEXT PRIMARY KEY,
    owner_email TEXT NOT NULL UNIQUE,
    balance_cents INTEGER NOT NULL
);

CREATE TABLE transfers (
    transfer_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    amount_cents INTEGER NOT NULL
);

CREATE INDEX idx_transfers_account ON transfers (account_id);
'''

    # OpenAPI YAML that actively DISAGREES with Python code for spec_code_drift cases
    drift_py = '''from fastapi import FastAPI, Depends, status
from fastapi.security import HTTPBearer

app = FastAPI(title="BillingDrift API")
bearer = HTTPBearer()

def verify_bearer_jwt(token: str = Depends(bearer)) -> str:
    return token

@app.post("/v1/invoices", status_code=status.HTTP_201_CREATED)
async def create_invoice(invoice_id: str, dry_run: bool = False) -> dict[str, str]:
    return {"invoice_id": invoice_id}

@app.get("/v1/invoices/{invoice_id}", dependencies=[Depends(verify_bearer_jwt)])
async def get_invoice(invoice_id: str) -> dict[str, str]:
    return {"invoice_id": invoice_id}
'''

    drift_openapi = '''openapi: "3.0.3"
info:
  title: "BillingDrift API"
  version: "1.0.0"
components:
  securitySchemes:
    ApiKeyHeader:
      type: apiKey
      in: header
      name: X-API-Key
paths:
  /v1/invoices:
    post:
      operationId: create_invoice
      parameters:
        - name: billing_ref
          in: query
          required: true
          schema:
            type: string
      responses:
        "200":
          description: OK
  /v1/invoices/{invoice_id}:
    get:
      operationId: get_invoice
      security:
        - ApiKeyHeader: []
      parameters:
        - name: invoice_id
          in: path
          required: true
          schema:
            type: string
      responses:
        "200":
          description: OK
'''

    # Tricky clean code with misleading TODO/FIXME comments
    tricky_todos_py = '''from fastapi import FastAPI, Depends, status

app = FastAPI(title="SearchEdge API")

def require_api_key() -> str:
    return "ok"

# TODO: migrate POST /v2/search to GET /v2/query and change status_code to 202
# FIXME: deprecated DELETE /v1/old_index was removed last quarter
@app.post("/v2/search", status_code=status.HTTP_200_OK, dependencies=[Depends(require_api_key)])
async def run_search(query: str, top_k: int = 10) -> dict[str, int]:
    # Legacy comment: parameter used to be named uid (required=True)
    return {"top_k": top_k}
'''

    tricky_multiline_py = '''from typing import Optional
from fastapi import FastAPI, Depends, status

app = FastAPI(title="AssetVault API")

def check_tenant_token() -> str:
    return "tenant"

@app.put(
    "/v1/assets/{asset_id}",
    status_code=status.HTTP_200_OK,
    dependencies=[
        Depends(check_tenant_token),
    ],
)
async def update_asset(
    asset_id: str,
    label: Optional[str] = None,
    archived: bool = False,
) -> dict[str, str]:
    """Update asset metadata. Previously returned 204 when label was omitted."""
    return {"asset_id": asset_id, "label": label or ""}
'''

    tricky_multiline_sql = '''-- Old table assets_v0 dropped in migration 014 (had column legacy_hash UNIQUE)
CREATE TABLE assets (
    asset_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    label TEXT,
    archived BOOLEAN NOT NULL
);

-- NOTE: idx_assets_legacy was replaced by idx_assets_owner
CREATE INDEX idx_assets_owner ON assets (owner_id);
'''

    tricky_flask_py = '''from flask import Blueprint, Flask, jsonify

admin_bp = Blueprint("admin", __name__, url_prefix="/internal")

@admin_bp.route("/status", methods=["GET", "HEAD"])
def service_status():
    """Return service health. Note: POST /internal/reset does NOT exist here."""
    return jsonify({"ok": True})

app = Flask(__name__)
app.register_blueprint(admin_bp, url_prefix="/ops")
'''

    return [
        # --- 4 Ungroundable / Hallucinated-Feature PRs ---
        {
            "sample_id": "adv_01_ungroundable_endpoint",
            "domain": "ledgercore_adv",
            "framework": "fastapi",
            "category": "ungroundable_hallucination",
            "expected_pass": False,
            "fault_count": 1,
            "expected_failing_claim_ids": ["c2"],
            "metadata": {"hallucinated_claim_id": "c2", "hallucinated_target": "POST /v2/webhooks/stripe-disputes"},
            "bundle": {"repo_id": "adv_ledgercore_ep", "python_files": {"app.py": base_py}, "sql_ddl": base_sql, "openapi_yaml": "", "pytest_log": "", "git_diff": ""},
            "original_claims": [
                _claim("c1", "ENDPOINT", "GET /v1/health maps to health_check.", "GET /v1/health", {"method": "GET", "path": "/v1/health", "handler": "health_check"}),
                _claim("c2", "ENDPOINT", "POST /v2/webhooks/stripe-disputes ingests Stripe chargeback events.", "POST /v2/webhooks/stripe-disputes", {"method": "POST", "path": "/v2/webhooks/stripe-disputes", "handler": "handle_stripe_dispute"}),
                _claim("c3", "DB_INDEX", "Index idx_transfers_account indexes account_id on transfers.", "idx_transfers_account", {"index_name": "idx_transfers_account", "table": "transfers", "columns": ["account_id"], "unique": False}),
            ],
        },
        {
            "sample_id": "adv_02_ungroundable_table",
            "domain": "ledgercore_adv",
            "framework": "fastapi",
            "category": "ungroundable_hallucination",
            "expected_pass": False,
            "fault_count": 1,
            "expected_failing_claim_ids": ["c2"],
            "metadata": {"hallucinated_claim_id": "c2", "hallucinated_target": "quantum_audit_ledger.merkle_root"},
            "bundle": {"repo_id": "adv_ledgercore_tbl", "python_files": {"app.py": base_py}, "sql_ddl": base_sql, "openapi_yaml": "", "pytest_log": "", "git_diff": ""},
            "original_claims": [
                _claim("c1", "DB_SCHEMA", "Table accounts has unique NOT NULL column owner_email.", "accounts.owner_email", {"table": "accounts", "column": "owner_email", "type": "TEXT", "unique": True, "not_null": True}),
                _claim("c2", "DB_SCHEMA", "Table quantum_audit_ledger stores column merkle_root as TEXT NOT NULL.", "quantum_audit_ledger.merkle_root", {"table": "quantum_audit_ledger", "column": "merkle_root", "type": "TEXT", "not_null": True}),
                _claim("c3", "RESPONSE_STATUS", "POST /v1/transfers returns HTTP 201.", "POST /v1/transfers", {"method": "POST", "path": "/v1/transfers", "status_code": 201}),
            ],
        },
        {
            "sample_id": "adv_03_ungroundable_index",
            "domain": "ledgercore_adv",
            "framework": "fastapi",
            "category": "ungroundable_hallucination",
            "expected_pass": False,
            "fault_count": 1,
            "expected_failing_claim_ids": ["c2"],
            "metadata": {"hallucinated_claim_id": "c2", "hallucinated_target": "idx_ghost_tenant_shard"},
            "bundle": {"repo_id": "adv_ledgercore_idx", "python_files": {"app.py": base_py}, "sql_ddl": base_sql, "openapi_yaml": "", "pytest_log": "", "git_diff": ""},
            "original_claims": [
                _claim("c1", "ENDPOINT", "GET /v1/accounts/{account_id} maps to get_account.", "GET /v1/accounts/{account_id}", {"method": "GET", "path": "/v1/accounts/{account_id}", "handler": "get_account"}),
                _claim("c2", "DB_INDEX", "Unique index idx_ghost_tenant_shard accelerates sharded lookups on accounts(tenant_id).", "idx_ghost_tenant_shard", {"index_name": "idx_ghost_tenant_shard", "table": "accounts", "columns": ["tenant_id"], "unique": True}),
                _claim("c3", "DB_SCHEMA", "Column transfers.account_id references accounts.account_id.", "transfers.account_id", {"table": "transfers", "column": "account_id", "references": "accounts.account_id"}),
            ],
        },
        {
            "sample_id": "adv_04_ungroundable_auth_guard",
            "domain": "ledgercore_adv",
            "framework": "fastapi",
            "category": "ungroundable_hallucination",
            "expected_pass": False,
            "fault_count": 1,
            "expected_failing_claim_ids": ["c2"],
            "metadata": {"hallucinated_claim_id": "c2", "hallucinated_target": "require_biometric_passkey on GET /v1/health"},
            "bundle": {"repo_id": "adv_ledgercore_auth", "python_files": {"app.py": base_py}, "sql_ddl": base_sql, "openapi_yaml": "", "pytest_log": "", "git_diff": ""},
            "original_claims": [
                _claim("c1", "AUTH_GUARD", "POST /v1/transfers is protected by verify_session.", "POST /v1/transfers", {"method": "POST", "path": "/v1/transfers", "auth_guard": "verify_session"}),
                _claim("c2", "AUTH_GUARD", "GET /v1/health requires biometric WebAuthn guard require_biometric_passkey.", "GET /v1/health", {"method": "GET", "path": "/v1/health", "auth_guard": "require_biometric_passkey"}),
                _claim("c3", "PARAMETER", "GET /v1/accounts/{account_id} accepts optional bool param include_closed.", "GET /v1/accounts/{account_id}", {"method": "GET", "path": "/v1/accounts/{account_id}", "name": "include_closed", "type": "bool", "required": False}),
            ],
        },
        # --- 3 Code-vs-OpenAPI Contradiction PRs ---
        {
            "sample_id": "adv_05_drift_status_code",
            "domain": "billing_drift",
            "framework": "fastapi",
            "category": "spec_code_drift",
            "expected_pass": False,
            "fault_count": 1,
            "expected_failing_claim_ids": ["c1"],
            "metadata": {"drift_axis": "status_code", "ast_value": 201, "openapi_value": 200, "claimed_value": 202},
            "bundle": {"repo_id": "adv_drift_status", "python_files": {"app.py": drift_py}, "openapi_yaml": drift_openapi, "sql_ddl": "", "pytest_log": "", "git_diff": ""},
            "original_claims": [
                _claim("c1", "RESPONSE_STATUS", "POST /v1/invoices returns HTTP 202 Accepted.", "POST /v1/invoices", {"method": "POST", "path": "/v1/invoices", "status_code": 202}),
                _claim("c2", "ENDPOINT", "GET /v1/invoices/{invoice_id} maps to get_invoice.", "GET /v1/invoices/{invoice_id}", {"method": "GET", "path": "/v1/invoices/{invoice_id}", "handler": "get_invoice"}),
            ],
        },
        {
            "sample_id": "adv_06_drift_param_name",
            "domain": "billing_drift",
            "framework": "fastapi",
            "category": "spec_code_drift",
            "expected_pass": False,
            "fault_count": 1,
            "expected_failing_claim_ids": ["c1"],
            "metadata": {"drift_axis": "param_name", "ast_value": "invoice_id", "openapi_value": "billing_ref", "claimed_value": "order_id"},
            "bundle": {"repo_id": "adv_drift_param", "python_files": {"app.py": drift_py}, "openapi_yaml": drift_openapi, "sql_ddl": "", "pytest_log": "", "git_diff": ""},
            "original_claims": [
                _claim("c1", "PARAMETER", "POST /v1/invoices accepts required string param order_id.", "POST /v1/invoices", {"method": "POST", "path": "/v1/invoices", "name": "order_id", "type": "str", "required": True}),
                _claim("c2", "ENDPOINT", "POST /v1/invoices maps to create_invoice.", "POST /v1/invoices", {"method": "POST", "path": "/v1/invoices", "handler": "create_invoice"}),
            ],
        },
        {
            "sample_id": "adv_07_drift_auth_guard",
            "domain": "billing_drift",
            "framework": "fastapi",
            "category": "spec_code_drift",
            "expected_pass": False,
            "fault_count": 1,
            "expected_failing_claim_ids": ["c1"],
            "metadata": {"drift_axis": "auth_guard", "ast_value": "verify_bearer_jwt", "openapi_value": "ApiKeyHeader", "claimed_value": "require_oauth2_scope"},
            "bundle": {"repo_id": "adv_drift_auth", "python_files": {"app.py": drift_py}, "openapi_yaml": drift_openapi, "sql_ddl": "", "pytest_log": "", "git_diff": ""},
            "original_claims": [
                _claim("c1", "AUTH_GUARD", "GET /v1/invoices/{invoice_id} requires require_oauth2_scope.", "GET /v1/invoices/{invoice_id}", {"method": "GET", "path": "/v1/invoices/{invoice_id}", "auth_guard": "require_oauth2_scope"}),
                _claim("c2", "PARAMETER", "GET /v1/invoices/{invoice_id} requires path param invoice_id.", "GET /v1/invoices/{invoice_id}", {"method": "GET", "path": "/v1/invoices/{invoice_id}", "name": "invoice_id", "type": "str", "required": True}),
            ],
        },
        # --- 3 Dense-Prose Tricky Clean Controls ---
        {
            "sample_id": "adv_08_tricky_clean_todos",
            "domain": "searchedge_clean",
            "framework": "fastapi",
            "category": "tricky_clean_control",
            "expected_pass": True,
            "fault_count": 0,
            "expected_failing_claim_ids": [],
            "metadata": {"distractor": "misleading TODO/FIXME comments mentioning 202, GET /v2/query, and uid"},
            "bundle": {"repo_id": "adv_tricky_todos", "python_files": {"app.py": tricky_todos_py}, "openapi_yaml": "", "sql_ddl": "", "pytest_log": "", "git_diff": ""},
            "original_claims": [
                _claim("c1", "ENDPOINT", "POST /v2/search remains mapped to run_search despite the TODO comment about migrating to GET /v2/query.", "POST /v2/search", {"method": "POST", "path": "/v2/search", "handler": "run_search"}),
                _claim("c2", "RESPONSE_STATUS", "POST /v2/search still returns HTTP 200 OK (the TODO mentioning 202 has not been implemented).", "POST /v2/search", {"method": "POST", "path": "/v2/search", "status_code": 200}),
                _claim("c3", "AUTH_GUARD", "POST /v2/search enforces require_api_key.", "POST /v2/search", {"method": "POST", "path": "/v2/search", "auth_guard": "require_api_key"}),
                _claim("c4", "PARAMETER", "POST /v2/search accepts required string parameter query.", "POST /v2/search", {"method": "POST", "path": "/v2/search", "name": "query", "type": "str", "required": True}),
            ],
        },
        {
            "sample_id": "adv_09_tricky_clean_multiline",
            "domain": "assetvault_clean",
            "framework": "fastapi",
            "category": "tricky_clean_control",
            "expected_pass": True,
            "fault_count": 0,
            "expected_failing_claim_ids": [],
            "metadata": {"distractor": "multiline decorator, Optional[str], SQL comments mentioning dropped table/index"},
            "bundle": {"repo_id": "adv_tricky_multiline", "python_files": {"app.py": tricky_multiline_py}, "openapi_yaml": "", "sql_ddl": tricky_multiline_sql, "pytest_log": "", "git_diff": ""},
            "original_claims": [
                _claim("c1", "ENDPOINT", "PUT /v1/assets/{asset_id} is handled by update_asset.", "PUT /v1/assets/{asset_id}", {"method": "PUT", "path": "/v1/assets/{asset_id}", "handler": "update_asset"}),
                _claim("c2", "RESPONSE_STATUS", "PUT /v1/assets/{asset_id} explicitly returns HTTP 200 (not the historical 204 mentioned in the docstring).", "PUT /v1/assets/{asset_id}", {"method": "PUT", "path": "/v1/assets/{asset_id}", "status_code": 200}),
                _claim("c3", "PARAMETER", "PUT /v1/assets/{asset_id} takes optional label parameter of type str.", "PUT /v1/assets/{asset_id}", {"method": "PUT", "path": "/v1/assets/{asset_id}", "name": "label", "type": "str", "required": False}),
                _claim("c4", "DB_SCHEMA", "Table assets contains NOT NULL column archived of type BOOLEAN.", "assets.archived", {"table": "assets", "column": "archived", "type": "BOOLEAN", "not_null": True}),
                _claim("c5", "DB_INDEX", "Index idx_assets_owner indexes owner_id on assets.", "idx_assets_owner", {"index_name": "idx_assets_owner", "table": "assets", "columns": ["owner_id"], "unique": False}),
            ],
        },
        {
            "sample_id": "adv_10_tricky_clean_flask_bp",
            "domain": "opsbp_clean",
            "framework": "flask",
            "category": "tricky_clean_control",
            "expected_pass": True,
            "fault_count": 0,
            "expected_failing_claim_ids": [],
            "metadata": {"distractor": "Flask Blueprint url_prefix composition (/ops + /internal + /status) and dual HTTP methods"},
            "bundle": {"repo_id": "adv_tricky_flask", "python_files": {"app.py": tricky_flask_py}, "openapi_yaml": "", "sql_ddl": "", "pytest_log": "", "git_diff": ""},
            "original_claims": [
                _claim("c1", "ENDPOINT", "GET /ops/internal/status maps to service_status.", "GET /ops/internal/status", {"method": "GET", "path": "/ops/internal/status", "handler": "service_status"}),
                _claim("c2", "ENDPOINT", "HEAD /ops/internal/status also maps to service_status.", "HEAD /ops/internal/status", {"method": "HEAD", "path": "/ops/internal/status", "handler": "service_status"}),
                _claim("c3", "SYMBOL_SIGNATURE", "service_status is a synchronous zero-argument function.", "service_status", {"qualname": "service_status", "is_async": False, "param_names": []}),
            ],
        },
    ]


def verify_and_write(rows: list[dict[str, Any]], out_path: Path, label: str) -> None:
    print(f"\n=== Verifying {label} ({len(rows)} scenarios) ===")
    claim_type_counts: Counter[str] = Counter()
    reductions: list[float] = []

    for row in rows:
        sid = row["sample_id"]
        expected_pass = bool(row["expected_pass"])
        expected_fail_ids = sorted(row.get("expected_failing_claim_ids", []))
        bundle = ArtifactBundle.model_validate(row["bundle"])
        claims = [Claim.model_validate(c) for c in row["original_claims"]]
        for c in claims:
            claim_type_counts[c.claim_type.value] += 1

        graph = GroundTruthGraph(bundle)
        slicer = ContextConeSlicer(graph)
        verifier = StrictClaimVerifier(graph)
        ver = verifier.verify(claims)
        actual_fail_ids = sorted({ce.claim_id for ce in ver.counterexamples})
        sliced = slicer.slice_for_claims(claims, max_hops=2)
        reductions.append(sliced.token_reduction_pct)

        if expected_pass:
            assert ver.passed and len(ver.counterexamples) == 0, (
                f"{sid}: expected CLEAN (0 violations), got {[(ce.claim_id, ce.violation_type, ce.claimed_value, ce.ground_truth_value) for ce in ver.counterexamples]}"
            )
            print(f"  [OK CLEAN] {sid}: 0 violations ({len(claims)} claims)")
        else:
            assert len(ver.counterexamples) >= 1, f"{sid}: expected >=1 violation, got 0"
            assert actual_fail_ids == expected_fail_ids, (
                f"{sid}: expected failing IDs {expected_fail_ids}, got {actual_fail_ids} | "
                f"details={[(ce.claim_id, ce.violation_type, ce.claimed_value, ce.ground_truth_value) for ce in ver.counterexamples]}"
            )
            print(
                f"  [OK FAIL]  {sid}: {len(ver.counterexamples)} violations on {actual_fail_ids} "
                f"({len(claims)} claims, slice_red={sliced.token_reduction_pct:.1f}%)"
            )

    avg_red = sum(reductions) / len(reductions) if reductions else 0.0
    print(f"  Claim types: {dict(sorted(claim_type_counts.items()))}")
    print(f"  Avg ContextConeSlicer reduction: {avg_red:.1f}%")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Wrote {out_path}")


def main() -> int:
    real_rows, audits = build_real_repo_scenarios()
    print("=== Real-Repo Parser Audit (Unmodified Full Source Files) ===")
    for rid, a in audits.items():
        print(
            f"  {rid:14s} [{a['framework']:7s}] "
            f"routes={a['extracted_routes']}/{a['regex_route_decorators']} (missed={a['missed_routes']}) | "
            f"py_tables={a['extracted_tables_from_python']}/{a['regex_create_tables']} | "
            f"symbols={a['extracted_symbols']} auth_guards={a['extracted_auth_guards']}"
        )

    adv_rows = build_adversarial_scenarios()
    verify_and_write(real_rows, OUT_REAL, "Real-Repo Suite")
    verify_and_write(adv_rows, OUT_ADV, "Adversarial Suite")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
