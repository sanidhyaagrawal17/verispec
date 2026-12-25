"""Unit tests for the closed-loop CEGIS repair engine and LLM clients."""

from __future__ import annotations

import json

import httpx
import pytest

from verispec.cegis import (
    CEGISRepairLoop,
    DeterministicRepairMockClient,
    OpenAICompatibleClient,
    extract_json_object,
)
from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim, ClaimType
from verispec.verifier import StrictClaimVerifier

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


@pytest.fixture
def env() -> tuple[StrictClaimVerifier, ContextConeSlicer]:
    bundle = ArtifactBundle(
        repo_id="items-svc",
        python_files={"app/main.py": _PYTHON},
        sql_ddl=_SQL,
        pytest_log=_PYTEST,
    )
    graph = GroundTruthGraph(bundle)
    return StrictClaimVerifier(graph), ContextConeSlicer(graph)


def test_zero_round_already_valid(env: tuple[StrictClaimVerifier, ContextConeSlicer]) -> None:
    verifier, slicer = env
    mock = DeterministicRepairMockClient()
    loop = CEGISRepairLoop(verifier, slicer, mock, max_rounds=3)

    claims = [
        Claim(
            claim_id="c1",
            claim_type=ClaimType.ENDPOINT,
            target="POST /items",
            text="POST /items creates an item",
        ),
        Claim(
            claim_id="c2",
            claim_type=ClaimType.TEST_METRIC,
            target="pytest_summary",
            text="10 passed",
            attributes={"passed": 10},
        ),
    ]
    res = loop.run(claims)
    assert res.converged is True
    assert res.rounds_used == 0
    assert res.initial_violations == 0
    assert res.final_violations == 0
    assert res.collateral_regressions == 0
    assert mock.calls == 0


def test_one_round_convergence(env: tuple[StrictClaimVerifier, ContextConeSlicer]) -> None:
    verifier, slicer = env
    mock = DeterministicRepairMockClient()
    loop = CEGISRepairLoop(verifier, slicer, mock, max_rounds=3)

    claims = [
        Claim(
            claim_id="pass1",
            claim_type=ClaimType.ENDPOINT,
            target="GET /health",
            text="GET /health exists",
        ),
        Claim(
            claim_id="bad_ep",
            claim_type=ClaimType.ENDPOINT,
            target="PUT /items",
            text="PUT /items creates an item",
        ),
        Claim(
            claim_id="bad_status",
            claim_type=ClaimType.RESPONSE_STATUS,
            target="POST /items",
            text="POST /items returns 200",
            attributes={"status_code": 200},
        ),
        Claim(
            claim_id="bad_test",
            claim_type=ClaimType.TEST_METRIC,
            target="pytest_summary",
            text="15 passed",
            attributes={"passed": 15},
        ),
    ]
    res = loop.run(claims)
    assert res.converged is True
    assert res.rounds_used == 1
    assert res.initial_violations == 3
    assert res.final_violations == 0
    assert res.collateral_regressions == 0
    assert len(res.history) == 2


def test_two_round_convergence(env: tuple[StrictClaimVerifier, ContextConeSlicer]) -> None:
    verifier, slicer = env
    mock = DeterministicRepairMockClient(fail_first_n_rounds=1)
    loop = CEGISRepairLoop(verifier, slicer, mock, max_rounds=3)

    claims = [
        Claim(
            claim_id="bad_col",
            claim_type=ClaimType.DB_SCHEMA,
            target="items.nam",
            text="items.nam column",
            attributes={"table": "items", "column": "nam"},
        ),
    ]
    res = loop.run(claims)
    assert res.converged is True
    assert res.rounds_used == 2
    assert res.initial_violations == 1
    assert res.final_violations == 0
    assert res.collateral_regressions == 0
    assert mock.calls == 2


def test_collateral_regression_tracking(env: tuple[StrictClaimVerifier, ContextConeSlicer]) -> None:
    verifier, slicer = env
    regressed_passing_claim = {
        "claim_id": "pass1",
        "claim_type": "ENDPOINT",
        "target": "DELETE /nonexistent",
        "text": "broken claim",
        "attributes": {},
        "source_span": "",
    }
    mock = DeterministicRepairMockClient(inject_regression=regressed_passing_claim)
    loop = CEGISRepairLoop(verifier, slicer, mock, max_rounds=3)

    claims = [
        Claim(
            claim_id="pass1",
            claim_type=ClaimType.ENDPOINT,
            target="GET /health",
            text="GET /health exists",
        ),
        Claim(
            claim_id="bad_status",
            claim_type=ClaimType.RESPONSE_STATUS,
            target="POST /items",
            text="POST /items returns 200",
            attributes={"status_code": 200},
        ),
    ]
    res = loop.run(claims)
    # OWASP LLM01 failing_ids lock rejects LLM attempts to mutate passing claim 'pass1'.
    assert res.collateral_regressions == 0
    assert res.converged is True
    assert res.final_violations == 0
    pass1 = next(c for c in res.final_claims if c.claim_id == "pass1")
    assert pass1.target == "GET /health"
    assert pass1.text == "GET /health exists"


def test_max_rounds_fail_closed(env: tuple[StrictClaimVerifier, ContextConeSlicer]) -> None:
    verifier, slicer = env
    mock = DeterministicRepairMockClient(unrepairable=True)
    loop = CEGISRepairLoop(verifier, slicer, mock, max_rounds=2)

    claims = [
        Claim(
            claim_id="unfixable",
            claim_type=ClaimType.TEST_METRIC,
            target="pytest_summary",
            text="999 passed",
            attributes={"passed": 999},
        ),
    ]
    res = loop.run(claims)
    assert res.converged is False
    assert res.rounds_used == 2
    assert res.final_violations == 1
    assert "[UNVERIFIED - FAIL-CLOSED SUMMARY]" in res.final_text
    assert "TEST_COUNT_MISMATCH" in res.final_text


def test_extract_json_strips_thought_and_fences() -> None:
    raw = (
        "<thought>Let me check the counterexample carefully.\n"
        "The status code should be 201.</thought>\n"
        "Here is the repaired specification:\n"
        "```json\n"
        '{"repaired_claims": [{"claim_id": "c1"}]}\n'
        "```\n"
        "Hope this helps!"
    )
    parsed = extract_json_object(raw)
    assert parsed == {"repaired_claims": [{"claim_id": "c1"}]}


def test_extract_json_plain_object_with_prefix() -> None:
    raw = 'Reasoning: done. {"ok": true, "count": 2}'
    assert extract_json_object(raw) == {"ok": True, "count": 2}


def test_openai_compatible_client_mock_transport() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "<think>fixing</think>\n"
                                '```json\n{"repaired_claims": []}\n```'
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(transport=transport)
    client = OpenAICompatibleClient(
        base_url="http://localhost:11434",
        model="qwen2.5-coder:7b",
        api_key="test-key",
        client=http_client,
    )
    out = client.generate_json("sys", "usr")
    assert out == {"repaired_claims": []}
    assert captured["url"] == "http://localhost:11434/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    http_client.close()
