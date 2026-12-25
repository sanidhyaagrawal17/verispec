"""Tests for create_app() factory route extraction and platform API endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from verispec.api.app import create_app
from verispec.ground_truth.ast_extractor import extract_python_facts
from verispec.schemas import ArtifactBundle

_VERISPEC_ROOT = Path(__file__).resolve().parents[1]
_APP_PY = _VERISPEC_ROOT / "src" / "verispec" / "api" / "app.py"

_SAMPLE_PY = '''
from fastapi import FastAPI, Depends

def require_admin():
    return {"role": "admin"}

def create_service() -> FastAPI:
    api = FastAPI()

    @api.post("/api/v1/orders", status_code=201)
    async def create_order(customer_id: str, user=Depends(require_admin)) -> dict:
        return {"customer_id": customer_id}

    @api.get("/api/v1/orders/{order_id}")
    async def get_order(order_id: str) -> dict:
        return {"order_id": order_id}

    return api
'''

_SAMPLE_SQL = '''
CREATE TABLE orders (
    id UUID PRIMARY KEY,
    customer_id VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL
);
CREATE INDEX idx_orders_customer_status ON orders (customer_id, status);
'''

_SAMPLE_PYTEST = '''
---------- coverage: platform win32 ----------
TOTAL                 100     12    88%
=== 18 passed, 1 failed in 0.42s ===
'''


def _sample_bundle() -> dict[str, Any]:
    return ArtifactBundle(
        repo_id="orders-platform-test",
        python_files={"app/service.py": _SAMPLE_PY},
        sql_ddl=_SAMPLE_SQL,
        pytest_log=_SAMPLE_PYTEST,
    ).model_dump(mode="json")


@pytest.fixture
def platform_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    app = create_app(
        db_path=tmp_path / "platform.db",
        results_dir=tmp_path / "results",
    )
    return TestClient(app)


def test_create_app_factory_route_extraction_on_verispec_api() -> None:
    source = _APP_PY.read_text(encoding="utf-8")
    facts = extract_python_facts({"src/verispec/api/app.py": source})
    routes = [f for f in facts if f.kind == "route"]
    route_keys = {r.key for r in routes}

    assert len(routes) >= 6
    assert "GET /health" in route_keys
    assert "POST /api/v1/verify" in route_keys
    assert "POST /api/v1/cegis" in route_keys
    assert "GET /api/v1/rules" in route_keys
    assert "POST /api/v1/extract" in route_keys
    assert "POST /api/v1/parse-pr" in route_keys
    assert "POST /api/v1/scan-repo" in route_keys

    # Ensure line numbers point inside the factory function body
    verify_route = next(r for r in routes if r.key == "POST /api/v1/verify")
    assert verify_route.line_start > 1
    assert verify_route.file_path == "src/verispec/api/app.py"


def test_get_rules_endpoint(platform_client: TestClient) -> None:
    resp = platform_client.get("/api/v1/rules")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 8
    rules = body["rules"]
    assert len(rules) == 8

    expected_types = {
        "ENDPOINT",
        "PARAMETER",
        "RESPONSE_STATUS",
        "SYMBOL_SIGNATURE",
        "DB_SCHEMA",
        "DB_INDEX",
        "TEST_METRIC",
        "AUTH_GUARD",
    }
    assert {r["claim_type"] for r in rules} == expected_types
    required_fields = {
        "rule_id",
        "claim_type",
        "title",
        "violation_types",
        "description",
        "extractors",
        "severity",
        "example_catch",
    }
    for rule in rules:
        assert required_fields.issubset(rule.keys())
        assert isinstance(rule["violation_types"], list) and len(rule["violation_types"]) >= 1
        assert isinstance(rule["extractors"], list) and len(rule["extractors"]) >= 1


def test_post_extract_endpoint(platform_client: TestClient) -> None:
    resp = platform_client.post("/api/v1/extract", json={"bundle": _sample_bundle()})
    assert resp.status_code == 200
    body = resp.json()
    assert body["repo_id"] == "orders-platform-test"

    summary = body["summary"]
    assert summary["total_facts"] == len(body["facts"])
    assert summary["endpoints"] >= 2
    assert summary["auth_guards"] >= 1
    assert summary["db_tables"] == 1
    assert summary["db_indexes"] == 1
    assert summary["symbols"] >= 3
    assert summary["test_metrics"] == 1

    required_fact_keys = {
        "fact_id",
        "kind",
        "key",
        "file_path",
        "line_start",
        "summary",
        "attributes",
    }
    for fact in body["facts"]:
        assert required_fact_keys.issubset(fact.keys())


def test_post_parse_pr_and_verify_roundtrip(platform_client: TestClient) -> None:
    pr_md = """
## Summary
- Added `POST /api/v1/orders` returning HTTP 200, public (no auth required).
- Created index `idx_orders_customer_status` on orders (status, customer_id).
- Updated tests: 25 tests pass with 95% coverage.
"""
    parse_resp = platform_client.post(
        "/api/v1/parse-pr",
        json={"pr_markdown": pr_md, "repo_id": "orders-platform-test"},
    )
    assert parse_resp.status_code == 200
    parsed = parse_resp.json()
    assert parsed["parsed_count"] >= 5
    assert len(parsed["claims"]) == parsed["parsed_count"]
    assert isinstance(parsed["notes"], list)

    claim_types = {c["claim_type"] for c in parsed["claims"]}
    assert "ENDPOINT" in claim_types
    assert "RESPONSE_STATUS" in claim_types
    assert "AUTH_GUARD" in claim_types
    assert "DB_INDEX" in claim_types
    assert "TEST_METRIC" in claim_types

    # Parsed claims must plug directly into /api/v1/verify and catch violations
    verify_resp = platform_client.post(
        "/api/v1/verify",
        json={"bundle": _sample_bundle(), "claims": parsed["claims"]},
    )
    assert verify_resp.status_code == 200
    ver = verify_resp.json()["verification"]
    assert ver["passed"] is False
    vtypes = {ce["violation_type"] for ce in ver["counterexamples"]}
    assert "STATUS_CODE_MISMATCH" in vtypes
    assert "AUTH_GUARD_MISMATCH" in vtypes
    assert "INDEX_COLUMNS_MISMATCH" in vtypes
    assert "TEST_COUNT_MISMATCH" in vtypes

    # Arbitrary/empty input must never crash
    empty_resp = platform_client.post("/api/v1/parse-pr", json={"pr_markdown": "   "})
    assert empty_resp.status_code == 200
    assert empty_resp.json()["parsed_count"] == 0


def test_post_scan_repo_endpoint(platform_client: TestClient) -> None:
    reg = platform_client.post(
        "/api/v1/auth/register",
        json={
            "email": "scanadmin@example.com",
            "password": "StrongPassword1!",
            "display_name": "Scan Admin",
        },
    )
    assert reg.status_code == 200
    csrf_hdr = {"X-CSRF-Token": reg.json()["csrf_token"]}

    resp = platform_client.post(
        "/api/v1/scan-repo",
        json={"repo_path": str(_VERISPEC_ROOT), "max_python_files": 25},
        headers=csrf_hdr,
    )
    assert resp.status_code == 200
    body = resp.json()
    stats = body["stats"]
    bundle = body["bundle"]

    assert stats["python_files"] >= 1
    assert stats["python_files"] <= 25
    assert bundle["repo_id"] == _VERISPEC_ROOT.name
    assert len(bundle["python_files"]) == stats["python_files"]
    assert "scanned_path" not in stats
    assert stats["repo_id"] == bundle["repo_id"]
    assert isinstance(stats["has_openapi"], bool)
    assert isinstance(stats["has_sql"], bool)
    assert isinstance(stats["has_pytest"], bool)

    # Ensure skipped directories are never included
    for rel_path in bundle["python_files"]:
        parts = set(Path(rel_path).parts)
        assert not parts.intersection({".git", ".venv", "venv", "node_modules", "__pycache__"})

    # Ensure /api/v1/extract works directly on the scanned bundle
    ext_resp = platform_client.post("/api/v1/extract", json={"bundle": bundle})
    assert ext_resp.status_code == 200
    assert ext_resp.json()["summary"]["total_facts"] > 0

    # Nonexistent path returns clean HTTP 400
    bad_resp = platform_client.post(
        "/api/v1/scan-repo",
        json={"repo_path": str(_VERISPEC_ROOT / "does_not_exist_xyz_999")},
        headers=csrf_hdr,
    )
    assert bad_resp.status_code == 400
