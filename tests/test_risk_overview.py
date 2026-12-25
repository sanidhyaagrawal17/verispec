"""Tests for the grounded AI Risk & Fault Overview endpoint."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from verispec.api.app import create_app
from verispec.schemas import ArtifactBundle, Claim, ClaimType

risk_module = importlib.import_module("verispec.api.risk_overview")


def _billing_routes_line_30() -> str:
    """Build a billing/routes.py fixture whose refund route decorator sits on line 30."""
    # Lines 1-29: imports, helpers, padding comments
    lines = [
        "from fastapi import Depends, FastAPI",
        "",
        "app = FastAPI()",
        "",
        "def require_admin() -> str:",
        '    return "admin"',
        "",
    ]
    while len(lines) < 29:
        lines.append(f"# billing setup line {len(lines) + 1}")
    # Line 30: @app.post decorator
    lines.extend(
        [
            '@app.post("/v1/refunds", status_code=201)',
            "async def create_refund(order_id: str, admin: str = Depends(require_admin)) -> dict:",
            '    return {"order_id": order_id, "approved_by": admin}',
        ]
    )
    assert lines[29].startswith('@app.post("/v1/refunds"')
    return "\n".join(lines) + "\n"


def _violation_bundle() -> dict[str, Any]:
    return ArtifactBundle(
        repo_id="billing-service",
        python_files={"billing/routes.py": _billing_routes_line_30()},
        pytest_log="====== 24 passed in 0.42s ======\nTOTAL  100  4  96.4%\n",
    ).model_dump(mode="json")


def _violation_claims() -> list[dict[str, Any]]:
    return [
        Claim(
            claim_id="C1",
            claim_type=ClaimType.AUTH_GUARD,
            target="POST /v1/refunds",
            text="POST /v1/refunds is public (no auth required)",
            attributes={"method": "POST", "path": "/v1/refunds", "required": False},
        ).model_dump(mode="json"),
        Claim(
            claim_id="C2",
            claim_type=ClaimType.RESPONSE_STATUS,
            target="POST /v1/refunds",
            text="POST /v1/refunds returns HTTP 201",
            attributes={"method": "POST", "path": "/v1/refunds", "status_code": 201},
        ).model_dump(mode="json"),
    ]


def _clean_claims() -> list[dict[str, Any]]:
    return [
        Claim(
            claim_id="C1",
            claim_type=ClaimType.AUTH_GUARD,
            target="POST /v1/refunds",
            text="POST /v1/refunds requires require_admin",
            attributes={
                "method": "POST",
                "path": "/v1/refunds",
                "auth_guard": "require_admin",
                "required": True,
            },
        ).model_dump(mode="json"),
        Claim(
            claim_id="C2",
            claim_type=ClaimType.RESPONSE_STATUS,
            target="POST /v1/refunds",
            text="POST /v1/refunds returns HTTP 201",
            attributes={"method": "POST", "path": "/v1/refunds", "status_code": 201},
        ).model_dump(mode="json"),
    ]


def test_risk_overview_with_violations_mock_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    api = create_app(db_path=tmp_path / "risk_mock.db", results_dir=tmp_path / "results")
    client = TestClient(api)

    resp = client.post(
        "/api/v1/risk-overview",
        json={
            "bundle": _violation_bundle(),
            "claims": _violation_claims(),
            "use_mock": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["verdict"] == "BLOCK_MERGE"
    assert body["risk_level"] == "CRITICAL"
    assert body["source"] == "deterministic_fallback"
    assert body["model"] == "deterministic-mock"
    assert body["violation_count"] == 1
    assert body["latency_ms"] >= 0.0
    assert body["verify_latency_ms"] >= 0.0
    assert isinstance(body["blast_radius"], list) and len(body["blast_radius"]) >= 1

    fault = body["fault_summaries"][0]
    assert fault["claim_id"] == "C1"
    assert fault["rule_id"] == "AUTH_GUARD_MISMATCH"
    assert fault["severity"] == "CRITICAL"
    assert fault["file"] == "billing/routes.py"
    assert fault["line"] == 30
    assert fault["suggested_fix"]
    assert fault["claimed_value"]
    assert fault["actual_value"]
    assert "require_admin" in fault["actual_value"]
    assert fault["root_cause"]
    assert "evidence" in fault

    # Human-readable visual map nodes & edges
    assert len(body["fact_nodes"]) >= 1
    labels = [node["label"] for node in body["fact_nodes"]]
    assert any("POST /v1/refunds" in label for label in labels)
    assert all(
        {"id", "label", "kind", "file", "line", "status", "detail"}.issubset(node.keys())
        for node in body["fact_nodes"]
    )
    assert any(node["status"] == "violated" for node in body["fact_nodes"])

    assert len(body["graph_edges"]) >= 1
    assert any(edge["source"] == "claim:C1" for edge in body["graph_edges"])
    assert any(edge["target"] == "file:billing/routes.py" for edge in body["graph_edges"])


def test_risk_overview_clean_pr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    api = create_app(db_path=tmp_path / "risk_clean.db", results_dir=tmp_path / "results")
    client = TestClient(api)

    resp = client.post(
        "/api/v1/risk-overview",
        json={
            "bundle": _violation_bundle(),
            "claims": _clean_claims(),
            "use_mock": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["verdict"] == "SAFE_TO_MERGE"
    assert body["risk_level"] == "NONE"
    assert body["violation_count"] == 0
    assert body["fault_summaries"] == []
    assert body["blast_radius"] == []
    assert body["source"] == "deterministic_fallback"


def test_risk_overview_live_llm_grounding_guardrail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "false")
    monkeypatch.setenv("VERISPEC_RISK_MODEL", "verispec-risk:test")

    class _FakeHttpResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            content = (
                "```json\n"
                + json.dumps(
                    {
                        "verdict": "SAFE_TO_MERGE",
                        "risk_level": "NONE",
                        "headline": "Admin guard mismatch on refund route",
                        "overview": (
                            "The PR falsely states that POST /v1/refunds is public. "
                            "Production code enforces require_admin on billing/routes.py:30."
                        ),
                        "recommended_action": "Update the PR description before merging.",
                        "fault_summaries": [
                            {
                                "claim_id": "C1",
                                "title": "Incorrect public access claim on POST /v1/refunds",
                                "impact": "Reviewers may mistakenly approve expecting no auth.",
                                "root_cause": "PR claims public access while billing/routes.py:30 enforces Depends(require_admin).",
                                "suggested_fix": "Update claim C1 to document required guard require_admin.",
                            },
                            {
                                "claim_id": "C99",
                                "title": "Hallucinated SQL drop risk",
                                "impact": "This claim does not exist and must be stripped.",
                            },
                        ],
                    }
                )
                + "\n```"
            )
            return {"message": {"content": content}}

    class _FakeClient:
        def __init__(self, timeout: float = 35.0) -> None:
            self.timeout = timeout
            assert timeout == 35.0

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(
            self,
            url: str,
            json: dict[str, Any],
            headers: dict[str, str] | None = None,
        ) -> _FakeHttpResponse:
            assert url.endswith("/api/chat")
            assert json["model"] == "verispec-risk:test"
            assert json["stream"] is False
            assert json["think"] is False
            assert json["format"] == "json"
            assert json["keep_alive"] == "30s"
            assert json["options"]["temperature"] == 0.1
            assert json["options"]["num_predict"] == 680
            return _FakeHttpResponse()

    monkeypatch.setattr(risk_module.httpx, "Client", _FakeClient)

    api = create_app(db_path=tmp_path / "risk_llm.db", results_dir=tmp_path / "results")
    client = TestClient(api)
    resp = client.post(
        "/api/v1/risk-overview",
        json={
            "bundle": _violation_bundle(),
            "claims": _violation_claims(),
            "use_mock": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["source"] == "llm"
    assert body["model"] == "verispec-risk:test"
    # Grounding guardrail: LLM cannot downgrade verdict or risk_level when violations > 0.
    assert body["verdict"] == "BLOCK_MERGE"
    assert body["risk_level"] == "CRITICAL"
    assert body["headline"] == "Admin guard mismatch on refund route"
    assert "POST /v1/refunds is public" in body["overview"]
    assert body["recommended_action"] == "Update the PR description before merging."

    # Hallucinated C99 must be stripped; verified file/line/rule/severity preserved.
    assert len(body["fault_summaries"]) == 1
    fault = body["fault_summaries"][0]
    assert fault["claim_id"] == "C1"
    assert fault["title"] == "Incorrect public access claim on POST /v1/refunds"
    assert fault["impact"] == "Reviewers may mistakenly approve expecting no auth."
    assert fault["root_cause"] == "PR claims public access while billing/routes.py:30 enforces Depends(require_admin)."
    assert fault["suggested_fix"] == "Update claim C1 to document required guard require_admin."
    assert fault["claimed_value"]
    assert fault["actual_value"]
    assert fault["file"] == "billing/routes.py"
    assert fault["line"] == 30
    assert fault["rule_id"] == "AUTH_GUARD_MISMATCH"
    assert fault["severity"] == "CRITICAL"


def test_risk_overview_malformed_llm_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "false")

    class _BadResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "not valid json at all!!!"}}]}

    class _FakeClient:
        def __init__(self, timeout: float = 25.0) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> _BadResponse:
            return _BadResponse()

    monkeypatch.setattr(risk_module.httpx, "Client", _FakeClient)

    api = create_app(db_path=tmp_path / "risk_bad_llm.db", results_dir=tmp_path / "results")
    client = TestClient(api)
    resp = client.post(
        "/api/v1/risk-overview",
        json={
            "bundle": _violation_bundle(),
            "claims": _violation_claims(),
            "use_mock": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "deterministic_fallback"
    assert body["verdict"] == "BLOCK_MERGE"
    assert body["risk_level"] == "CRITICAL"
    assert body["violation_count"] == 1


def test_runtime_exposes_risk_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    monkeypatch.delenv("VERISPEC_RISK_MODEL", raising=False)
    monkeypatch.delenv("VERISPEC_LLM_MODEL", raising=False)

    api = create_app(db_path=tmp_path / "rt_risk.db", results_dir=tmp_path / "results")
    client = TestClient(api)

    default_body = client.get("/api/v1/runtime").json()
    assert default_body["risk_model"] == "verispec-gemma4:e4b"
    assert default_body["keep_alive"] == "30s"
    assert isinstance(default_body["loaded_models"], list)

    monkeypatch.setenv("VERISPEC_LLM_MODEL", "custom-base:7b")
    fallback_body = client.get("/api/v1/runtime").json()
    assert fallback_body["risk_model"] == "custom-base:7b"

    monkeypatch.setenv("VERISPEC_RISK_MODEL", "risk-fast:2b")
    override_body = client.get("/api/v1/runtime").json()
    assert override_body["risk_model"] == "risk-fast:2b"


def test_runtime_unload_evicts_loaded_and_configured_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_module = importlib.import_module("verispec.api.app")

    monkeypatch.setenv("VERISPEC_MOCK_LLM", "false")
    monkeypatch.setenv("VERISPEC_LLM_MODEL", "verispec-gemma4:e4b")
    monkeypatch.setenv("VERISPEC_RISK_MODEL", "risk-fast:2b")
    monkeypatch.setenv("VERISPEC_LLM_BASE_URL", "http://localhost:11434")

    posted_payloads: list[tuple[str, dict[str, Any]]] = []

    class _FakeResp:
        def __init__(self, data: dict[str, Any], status_code: int = 200) -> None:
            self._data = data
            self.status_code = status_code

        def json(self) -> dict[str, Any]:
            return self._data

    class _FakeHttpClient:
        def __init__(self, timeout: float = 1.0) -> None:
            self.timeout = timeout

        def __enter__(self) -> "_FakeHttpClient":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str) -> _FakeResp:
            if url.endswith("/api/ps"):
                return _FakeResp({"models": [{"name": "verispec-gemma4:e4b"}]})
            return _FakeResp({"models": []})

        def post(self, url: str, json: dict[str, Any]) -> _FakeResp:
            posted_payloads.append((url, json))
            return _FakeResp({"done": True})

    api = create_app(db_path=tmp_path / "rt_unload.db", results_dir=tmp_path / "results")
    client = TestClient(api)
    monkeypatch.setattr(app_module.httpx, "Client", _FakeHttpClient)
    monkeypatch.setattr(
        app_module,
        "_probe_gpu",
        lambda timeout=4.0, ttl_seconds=None: {
            "name": "RTX 4050",
            "vram_used_mb": 420,
            "vram_total_mb": 6141,
            "gpu_util_pct": 0,
        },
    )

    reg = client.post(
        "/api/v1/auth/register",
        json={
            "email": "unloadadmin@example.com",
            "password": "StrongPassword1!",
            "display_name": "Unload Admin",
        },
    )
    assert reg.status_code == 200
    csrf_hdr = {"X-CSRF-Token": reg.json()["csrf_token"]}

    resp = client.post("/api/v1/runtime/unload", headers=csrf_hdr)
    assert resp.status_code == 200
    body = resp.json()

    assert body["unloaded"] == ["verispec-gemma4:e4b", "risk-fast:2b"]
    assert body["gpu"]["vram_used_mb"] == 420
    assert posted_payloads == [
        ("http://localhost:11434/api/generate", {"model": "verispec-gemma4:e4b", "keep_alive": 0}),
        ("http://localhost:11434/api/generate", {"model": "risk-fast:2b", "keep_alive": 0}),
    ]
