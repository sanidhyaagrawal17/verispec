"""Runtime telemetry, per-request LLM override, security headers, and SPA static serving tests."""

from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from verispec import __version__
from verispec.api.app import create_app
from verispec.schemas import ArtifactBundle, Claim, ClaimType

app_module = importlib.import_module("verispec.api.app")

_PYTHON = '''
from fastapi import FastAPI

app = FastAPI()

@app.post("/items", status_code=201)
async def create_item(name: str) -> dict:
    return {"name": name}
'''


def _sample_bundle() -> dict[str, Any]:
    return ArtifactBundle(
        repo_id="runtime-test-repo",
        python_files={"app/main.py": _PYTHON},
    ).model_dump(mode="json")


def _bad_claims() -> list[dict[str, Any]]:
    return [
        Claim(
            claim_id="bad_status",
            claim_type=ClaimType.RESPONSE_STATUS,
            target="POST /items",
            text="POST /items returns 200",
            attributes={"status_code": 200},
        ).model_dump(mode="json"),
    ]


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_runtime_endpoint_and_security_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    monkeypatch.delenv("VERISPEC_LLM_MODEL", raising=False)
    monkeypatch.setenv("VERISPEC_LLM_BASE_URL", "http://localhost:11434")

    monkeypatch.setattr(
        app_module,
        "_probe_available_models",
        lambda base_url, timeout=1.5: (True, ["verispec-gemma4:e4b", "llama3:8b"]),
    )
    monkeypatch.setattr(
        app_module,
        "_probe_gpu",
        lambda timeout=4.0, ttl_seconds=None: {
            "name": "NVIDIA GeForce RTX 4050 Laptop GPU",
            "vram_used_mb": 1200,
            "vram_total_mb": 6141,
            "gpu_util_pct": 12,
        },
    )

    api = create_app(db_path=tmp_path / "rt.db", results_dir=tmp_path / "results")
    client = TestClient(api)
    resp = client.get("/api/v1/runtime")
    assert resp.status_code == 200
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "strict-origin-when-cross-origin"

    body = resp.json()
    assert body["status"] == "ok"
    assert "db_journal_mode" not in body
    assert "llm_base_url" not in body
    assert body["version"] == __version__
    assert body["llm_mode"] == "mock"
    assert body["llm_ready"] is True
    assert body["ollama_available"] is True
    assert body["default_mock_llm"] is True
    assert body["llm_model"] == "deterministic-mock"
    assert body["available_models"] == ["verispec-gemma4:e4b", "llama3:8b"]
    assert body["gpu"]["name"] == "NVIDIA GeForce RTX 4050 Laptop GPU"
    assert body["gpu"]["vram_total_mb"] == 6141

    # Admin session receives internal telemetry fields
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "rtadmin@example.com", "password": "StrongPassword1!", "display_name": "RT Admin"},
    )
    assert reg.status_code == 200
    admin_body = client.get("/api/v1/runtime").json()
    assert admin_body["db_journal_mode"] == "wal"
    assert admin_body["llm_base_url"] == "http://localhost:11434"


def test_default_llm_model_env_is_verispec_gemma4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "false")
    monkeypatch.delenv("VERISPEC_LLM_MODEL", raising=False)
    monkeypatch.setattr(
        app_module,
        "_probe_available_models",
        lambda base_url, timeout=1.5: (False, []),
    )
    monkeypatch.setattr(app_module, "_probe_gpu", lambda timeout=4.0, ttl_seconds=None: None)

    api = create_app(db_path=tmp_path / "rt_live.db", results_dir=tmp_path / "results")
    client = TestClient(api)
    body = client.get("/api/v1/runtime").json()
    assert body["status"] == "ok"
    assert "db_journal_mode" not in body
    assert "llm_base_url" not in body
    assert body["llm_mode"] == "openai_compatible"
    assert body["llm_ready"] is False
    assert body["ollama_available"] is False
    assert body["default_mock_llm"] is False
    assert body["llm_model"] == "verispec-gemma4:e4b"
    assert body["gpu"] is None

    # Ollama reachable with 0 models pulled still reports ollama_available=True.
    monkeypatch.setattr(
        app_module,
        "_probe_available_models",
        lambda base_url, timeout=1.5: (True, []),
    )
    body_empty = client.get("/api/v1/runtime").json()
    assert body_empty["ollama_available"] is True
    assert body_empty["llm_ready"] is True
    assert body_empty["available_models"] == []


def test_gpu_probe_missing_and_ttl_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    app_module._gpu_cache_ts = 0.0
    app_module._gpu_cache_val = None

    calls = 0

    def fake_missing(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        raise FileNotFoundError("nvidia-smi not found")

    monkeypatch.setattr(subprocess, "run", fake_missing)
    assert app_module._probe_gpu(ttl_seconds=5.0) is None
    assert app_module._probe_gpu(ttl_seconds=5.0) is None
    assert calls == 1  # cached!

    # Reset and verify CSV parsing.
    app_module._gpu_cache_ts = 0.0
    app_module._gpu_cache_val = None

    class _Proc:
        returncode = 0
        stdout = "NVIDIA GeForce RTX 4050 Laptop GPU, 3812, 6141, 45\n"

    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: _Proc())
    info = app_module._probe_gpu(ttl_seconds=5.0)
    assert info == {
        "name": "NVIDIA GeForce RTX 4050 Laptop GPU",
        "vram_used_mb": 3812,
        "vram_total_mb": 6141,
        "gpu_util_pct": 45,
    }


def test_cegis_per_request_mock_and_live_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    api = create_app(db_path=tmp_path / "ovr.db", results_dir=tmp_path / "results")
    client = TestClient(api)

    # Unauthenticated caller cannot disable mock LLM or pass model_override
    anon_live = client.post(
        "/api/v1/cegis",
        json={
            "bundle": _sample_bundle(),
            "claims": _bad_claims(),
            "max_rounds": 2,
            "use_mock_llm": False,
            "model_override": "custom-verispec:e4b",
        },
    )
    assert anon_live.status_code == 403

    # Authenticate as admin for persistence & live override verification
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "ovradmin@example.com", "password": "StrongPassword1!", "display_name": "OVR Admin"},
    )
    assert reg.status_code == 200
    csrf_hdr = {"X-CSRF-Token": reg.json()["csrf_token"]}

    # Explicit mock override succeeds and reports llm_model.
    mock_resp = client.post(
        "/api/v1/cegis",
        json={
            "bundle": _sample_bundle(),
            "claims": _bad_claims(),
            "max_rounds": 2,
            "use_mock_llm": True,
        },
        headers=csrf_hdr,
    )
    assert mock_resp.status_code == 200
    mock_body = mock_resp.json()
    assert mock_body["llm_mode"] == "mock"
    assert mock_body["llm_model"] == "deterministic-mock"
    assert mock_body["result"]["converged"] is True

    # Persisted run for authenticated user includes bundle and original_claims for lossless Replay.
    run_detail = client.get(f"/api/v1/runs/{mock_body['run_id']}").json()
    assert run_detail["payload"]["bundle"]["repo_id"] == "runtime-test-repo"
    assert run_detail["payload"]["original_claims"][0]["claim_id"] == "bad_status"

    # Verify endpoint also persists bundle and original_claims for authenticated users.
    ver_resp = client.post(
        "/api/v1/verify",
        json={
            "bundle": _sample_bundle(),
            "claims": _bad_claims(),
        },
        headers=csrf_hdr,
    )
    assert ver_resp.status_code == 200
    ver_detail = client.get(f"/api/v1/runs/{ver_resp.json()['run_id']}").json()
    assert ver_detail["payload"]["bundle"]["repo_id"] == "runtime-test-repo"
    assert ver_detail["payload"]["original_claims"][0]["claim_id"] == "bad_status"

    # Explicit live override with unreachable endpoint returns clean 503 (never 500).
    def fake_fail(self: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(app_module.OpenAICompatibleClient, "generate_json", fake_fail)
    err_resp = client.post(
        "/api/v1/cegis",
        json={
            "bundle": _sample_bundle(),
            "claims": _bad_claims(),
            "max_rounds": 2,
            "use_mock_llm": False,
            "model_override": "custom-verispec:e4b",
        },
        headers=csrf_hdr,
    )
    assert err_resp.status_code == 503
    assert "custom-verispec:e4b" in err_resp.json()["detail"]

    # SSE stream emits clean error event on unreachable live override.
    with client.stream(
        "POST",
        "/api/v1/cegis/stream",
        json={
            "bundle": _sample_bundle(),
            "claims": _bad_claims(),
            "max_rounds": 2,
            "use_mock_llm": False,
            "model_override": "custom-verispec:e4b",
        },
        headers=csrf_hdr,
    ) as stream_resp:
        assert stream_resp.status_code == 200
        events = _parse_sse(stream_resp.read().decode("utf-8"))

    assert events[-1][0] == "error"
    assert events[-1][1]["llm_model"] == "custom-verispec:e4b"
    assert "connection refused" in events[-1][1]["error"]

    # SSE stream with mock override includes llm_model in done event.
    with client.stream(
        "POST",
        "/api/v1/cegis/stream",
        json={
            "bundle": _sample_bundle(),
            "claims": _bad_claims(),
            "max_rounds": 2,
            "use_mock_llm": True,
        },
        headers=csrf_hdr,
    ) as ok_stream:
        assert ok_stream.status_code == 200
        ok_events = _parse_sse(ok_stream.read().decode("utf-8"))

    assert ok_events[-1][0] == "done"
    assert ok_events[-1][1]["llm_model"] == "deterministic-mock"


def test_bench_summary_extended_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    rdir = tmp_path / "results"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "gpu_validation.json").write_text(
        json.dumps({"passed": True, "vram_peak_mb": 4200}), encoding="utf-8"
    )
    (rdir / "colab_eval_table.md").write_text(
        "| Model | Converged |\n|---|---|\n| gemma4 | 96% |\n", encoding="utf-8"
    )

    api = create_app(db_path=tmp_path / "bench_ext.db", results_dir=rdir)
    client = TestClient(api)
    body = client.get("/api/v1/bench/summary").json()
    assert body["gpu_validation"] == {"passed": True, "vram_peak_mb": 4200}
    assert "| gemma4 | 96% |" in body["colab_eval_table_md"]


def test_spa_static_serving_and_api_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text("<html><body>VeriSpec SPA</body></html>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('verispec');", encoding="utf-8")

    api = create_app(
        db_path=tmp_path / "spa.db",
        results_dir=tmp_path / "results",
        static_dir=dist_dir,
    )
    client = TestClient(api)

    for route in ("/", "/benchmarks", "/audit"):
        resp = client.get(route)
        assert resp.status_code == 200
        assert "VeriSpec SPA" in resp.text

    asset = client.get("/assets/app.js")
    assert asset.status_code == 200
    assert "verispec" in asset.text

    # API, health, docs, and openapi must not be shadowed.
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200

    missing_api = client.get("/api/v1/does-not-exist")
    assert missing_api.status_code == 404
    assert missing_api.json() == {"detail": "Not Found"}
