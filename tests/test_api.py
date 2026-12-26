"""FastAPI REST, SSE, and SQLite WAL audit store tests for VeriSpec."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from verispec import __version__
from verispec.api.app import create_app
from verispec.cegis.llm_client import DeterministicRepairMockClient
from verispec.schemas import ArtifactBundle, Claim, ClaimType

_PYTHON = '''
from fastapi import FastAPI, Depends

app = FastAPI()

def require_auth():
    return True

@app.post("/items", status_code=201)
async def create_item(name: str, user=Depends(require_auth)) -> dict:
    return {"name": name}

@app.get("/health")
def health() -> dict:
    return {"ok": True}
'''

_SQL = '''
CREATE TABLE items (
    id SERIAL PRIMARY KEY,
    name VARCHAR(120) NOT NULL UNIQUE
);
CREATE UNIQUE INDEX idx_items_name ON items (name);
'''

_PYTEST = "=== 10 passed, 0 failed in 0.10s ===\nTOTAL 50 5 90%"


def _sample_bundle() -> dict[str, Any]:
    return ArtifactBundle(
        repo_id="items-api-test",
        python_files={"app/main.py": _PYTHON},
        sql_ddl=_SQL,
        pytest_log=_PYTEST,
    ).model_dump(mode="json")


def _valid_claims() -> list[dict[str, Any]]:
    return [
        Claim(
            claim_id="c_ep",
            claim_type=ClaimType.ENDPOINT,
            target="POST /items",
            text="POST /items creates an item",
        ).model_dump(mode="json"),
        Claim(
            claim_id="c_test",
            claim_type=ClaimType.TEST_METRIC,
            target="pytest_summary",
            text="10 passed",
            attributes={"passed": 10},
        ).model_dump(mode="json"),
    ]


def _adversarial_claims() -> list[dict[str, Any]]:
    return [
        Claim(
            claim_id="pass_health",
            claim_type=ClaimType.ENDPOINT,
            target="GET /health",
            text="GET /health exists",
        ).model_dump(mode="json"),
        Claim(
            claim_id="bad_method",
            claim_type=ClaimType.ENDPOINT,
            target="PUT /items",
            text="PUT /items creates an item",
        ).model_dump(mode="json"),
        Claim(
            claim_id="bad_status",
            claim_type=ClaimType.RESPONSE_STATUS,
            target="POST /items",
            text="POST /items returns 200",
            attributes={"status_code": 200},
        ).model_dump(mode="json"),
        Claim(
            claim_id="bad_count",
            claim_type=ClaimType.TEST_METRIC,
            target="pytest_summary",
            text="99 passed",
            attributes={"passed": 99},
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


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    db_file = tmp_path / "audit.db"
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(db_path=db_file, results_dir=results_dir)
    return TestClient(app)


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["version"] == __version__
    assert body["verifier_mode"] == "deterministic"
    assert body["llm_mode"] == "mock"
    assert body["llm_ready"] is True
    assert "db_journal_mode" not in body
    assert "llm_base_url" not in body


def test_verify_valid_and_adversarial(api_client: TestClient) -> None:
    ok_resp = api_client.post(
        "/api/v1/verify",
        json={"bundle": _sample_bundle(), "claims": _valid_claims()},
    )
    assert ok_resp.status_code == 200
    ok_body = ok_resp.json()
    assert ok_body["verification"]["passed"] is True
    assert ok_body["verification"]["failed_claims"] == 0
    assert ok_body["verification"]["counterexamples"] == []
    assert ok_body["sliced_context"]["token_reduction_pct"] >= 0.0
    assert ok_body["run_id"]

    bad_resp = api_client.post(
        "/api/v1/verify",
        json={"bundle": _sample_bundle(), "claims": _adversarial_claims()},
    )
    assert bad_resp.status_code == 200
    bad_body = bad_resp.json()
    assert bad_body["verification"]["passed"] is False
    assert bad_body["verification"]["failed_claims"] == 3
    violation_types = {ce["violation_type"] for ce in bad_body["verification"]["counterexamples"]}
    assert "WRONG_HTTP_METHOD" in violation_types
    assert "STATUS_CODE_MISMATCH" in violation_types
    assert "TEST_COUNT_MISMATCH" in violation_types


def test_cegis_convergence_and_sqlite_wal_persistence(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/v1/cegis",
        json={
            "bundle": _sample_bundle(),
            "claims": _adversarial_claims(),
            "max_rounds": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["llm_mode"] == "mock"
    result = body["result"]
    assert result["converged"] is True
    assert result["initial_violations"] == 3
    assert result["final_violations"] == 0
    assert result["rounds_used"] == 1
    assert result["collateral_regressions"] == 0

    run_id = body["run_id"]
    list_resp = api_client.get("/api/v1/runs", params={"repo_id": "items-api-test"})
    assert list_resp.status_code == 200
    list_body = list_resp.json()
    assert list_body["count"] == 1
    assert list_body["runs"][0]["run_id"] == run_id
    assert list_body["runs"][0]["mode"] == "cegis"

    detail_resp = api_client.get(f"/api/v1/runs/{run_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["run_id"] == run_id
    assert detail["passed"] is True
    assert len(detail["cegis_rounds"]) == 2
    assert detail["cegis_rounds"][0]["round_idx"] == 0
    assert detail["cegis_rounds"][0]["passed"] is False
    assert detail["cegis_rounds"][1]["round_idx"] == 1
    assert detail["cegis_rounds"][1]["passed"] is True

    missing_resp = api_client.get("/api/v1/runs/nonexistent-id")
    assert missing_resp.status_code == 404


def test_cegis_stream_sse_framing(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "stream.db",
        results_dir=tmp_path / "results",
        llm_client=DeterministicRepairMockClient(),
        llm_mode_override="mock",
    )
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/v1/cegis/stream",
        json={
            "bundle": _sample_bundle(),
            "claims": _adversarial_claims(),
            "max_rounds": 3,
        },
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        raw = resp.read().decode("utf-8")

    events = _parse_sse(raw)
    names = [name for name, _ in events]
    for expected in ("slice", "verify", "counterexample", "repair_round", "done"):
        assert expected in names

    assert names[0] == "slice"
    assert names[-1] == "done"

    done_payload = events[-1][1]
    assert done_payload["result"]["converged"] is True
    assert done_payload["result"]["rounds_used"] == 1
    run_id = done_payload["run_id"]

    # Streamed run must be persisted in SQLite WAL store.
    detail_resp = client.get(f"/api/v1/runs/{run_id}")
    assert detail_resp.status_code == 200
    assert len(detail_resp.json()["cegis_rounds"]) == 2


def test_bench_summary_missing_and_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERISPEC_MOCK_LLM", "true")
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(db_path=tmp_path / "bench.db", results_dir=results_dir)
    client = TestClient(app)

    empty_resp = client.get("/api/v1/bench/summary")
    assert empty_resp.status_code == 200
    assert empty_resp.json() == {
        "zero_gpu_bench": None,
        "colab_eval_summary": None,
        "gpu_validation": None,
        "colab_eval_table_md": None,
        "ood_human_eval": None,
        "blindspot_audit": None,
        "ood_baseline_base_gemma4": None,
        "ood_baseline_gemma3": None,
        "v21_winner": None,
        "v21_local_q4km": None,
        "v21_local_antiforget": None,
        "v21_local_sft_guards_q4km": None,
        "v21_local_dpo_guards_q4km": None,
        "v21_local_dpo_antiforget": None,
        "v21_ablation_md": None,
    }

    (results_dir / "zero_gpu_bench.json").write_text(
        json.dumps({"cases": 500, "verifier": {"f1": 1.0}}), encoding="utf-8"
    )
    (results_dir / "colab_eval_summary.json").write_text(
        json.dumps({"model": "verispec-lora", "converged_rate": 0.96}), encoding="utf-8"
    )
    (results_dir / "ood_human_eval.json").write_text(
        json.dumps({"model": "verispec-gemma4:e4b", "regimes": {}}), encoding="utf-8"
    )
    (results_dir / "blindspot_audit.json").write_text(
        json.dumps({"model": "verispec-gemma4:e4b", "sections": {}}), encoding="utf-8"
    )
    (results_dir / "ood_baseline_base_gemma4_e4b_ctx8192.json").write_text(
        json.dumps({"model": "gemma4:e4b", "regimes": {}}), encoding="utf-8"
    )
    (results_dir / "ood_baseline_gemma3_4b.json").write_text(
        json.dumps({"model": "gemma3:4b", "regimes": {}}), encoding="utf-8"
    )
    v21_dir = results_dir / "v21"
    v21_dir.mkdir(parents=True, exist_ok=True)
    (v21_dir / "v21_winner.json").write_text(
        json.dumps({"winner": "v21-sft-pre-dpo"}), encoding="utf-8"
    )
    (v21_dir / "eval_v21_sft_local_q4km_n24.json").write_text(
        json.dumps({"model": "verispec-gemma4-e4b-v2.1-q4_k_m", "n": 24}), encoding="utf-8"
    )
    (v21_dir / "antiforget_v21_sft_local_q4km.json").write_text(
        json.dumps({"pass_rate": 1.0}), encoding="utf-8"
    )
    (v21_dir / "eval_v21_sft_guards_local_q4km_n24.json").write_text(
        json.dumps({"model": "verispec-gemma4-e4b-v2.1-q4_k_m", "cegis3_pass": 0.958, "n": 24}),
        encoding="utf-8",
    )
    (v21_dir / "eval_v21_dpo_guards_local_q4km_n24.json").write_text(
        json.dumps({"model": "verispec-gemma4-e4b-v2.1-dpo-q4_k_m", "cegis3_pass": 1.0, "n": 24}),
        encoding="utf-8",
    )
    (v21_dir / "antiforget_v21_dpo_local_q4km.json").write_text(
        json.dumps({"pass_rate": 1.0, "leaks": 0}), encoding="utf-8"
    )
    (v21_dir / "distill_v21_ablation_report.md").write_text(
        "# v2.1 Ablation Report\n", encoding="utf-8"
    )

    full_resp = client.get("/api/v1/bench/summary")
    assert full_resp.status_code == 200
    body = full_resp.json()
    assert body["zero_gpu_bench"]["cases"] == 500
    assert body["colab_eval_summary"]["converged_rate"] == 0.96
    assert body["ood_human_eval"]["model"] == "verispec-gemma4:e4b"
    assert body["blindspot_audit"]["model"] == "verispec-gemma4:e4b"
    assert body["ood_baseline_base_gemma4"]["model"] == "gemma4:e4b"
    assert body["ood_baseline_gemma3"]["model"] == "gemma3:4b"
    assert body["v21_winner"]["winner"] == "v21-sft-pre-dpo"
    assert body["v21_local_q4km"]["n"] == 24
    assert body["v21_local_antiforget"]["pass_rate"] == 1.0
    assert body["v21_local_sft_guards_q4km"]["cegis3_pass"] == 0.958
    assert body["v21_local_dpo_guards_q4km"]["cegis3_pass"] == 1.0
    assert body["v21_local_dpo_antiforget"]["leaks"] == 0
    assert body["v21_ablation_md"] == "# v2.1 Ablation Report\n"
