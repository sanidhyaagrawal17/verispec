"""Exhaustive unit tests for StrictClaimVerifier across all 8 ClaimTypes."""

from __future__ import annotations

import pytest

from verispec.ground_truth.slicer import GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim, ClaimType
from verispec.verifier import StrictClaimVerifier

_SAMPLE_PYTHON = '''
from fastapi import APIRouter, Depends, HTTPException, status

router = APIRouter(prefix="/orders")

def get_current_user():
    return {"id": 1}

class OrderService:
    async def fetch_order(self, order_id: int, include_items: bool = False) -> dict:
        return {"order_id": order_id}

@router.post("/{order_id}/cancel", status_code=status.HTTP_201_CREATED)
async def cancel_order(
    order_id: int,
    reason: str = "requested",
    user=Depends(get_current_user),
) -> dict:
    return {"order_id": order_id, "reason": reason}

@router.get("/health")
def health_check() -> dict:
    return {"status": "ok"}
'''

_SAMPLE_OPENAPI = '''
openapi: 3.0.3
info:
  title: Orders API
  version: 1.0.0
components:
  securitySchemes:
    BearerAuth:
      type: http
      scheme: bearer
      bearerFormat: JWT
paths:
  /orders/{order_id}/cancel:
    post:
      operationId: cancelOrder
      security:
        - BearerAuth: []
      parameters:
        - name: order_id
          in: path
          required: true
          schema:
            type: integer
        - name: reason
          in: query
          required: false
          schema:
            type: string
      responses:
        "201":
          description: Cancelled
        "404":
          description: Not found
'''

_SAMPLE_SQL = '''
CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE
);

CREATE TABLE orders (
    id BIGINT PRIMARY KEY,
    user_id INT NOT NULL REFERENCES users(id),
    total_cents INTEGER NOT NULL,
    notes TEXT
);

CREATE UNIQUE INDEX idx_orders_user_id ON orders (user_id, id);
CREATE INDEX idx_users_email ON users (email);
'''

_SAMPLE_PYTEST_LOG = '''
========================= test session starts =========================
platform linux -- Python 3.12.0, pytest-8.3.0
collected 25 items

tests/test_orders.py .........................                  [100%]

---------- coverage: platform linux, python 3.12.0 ----------
Name                 Stmts   Miss  Cover
----------------------------------------
app/orders.py          100     12    88%
----------------------------------------
TOTAL                  100     12    88%

=================== 23 passed, 1 failed, 1 skipped in 0.42s ===================
'''


@pytest.fixture
def bundle() -> ArtifactBundle:
    return ArtifactBundle(
        repo_id="orders-svc",
        python_files={"app/orders.py": _SAMPLE_PYTHON},
        openapi_yaml=_SAMPLE_OPENAPI,
        sql_ddl=_SAMPLE_SQL,
        pytest_log=_SAMPLE_PYTEST_LOG,
    )


@pytest.fixture
def verifier(bundle: ArtifactBundle) -> StrictClaimVerifier:
    return StrictClaimVerifier(bundle)


def test_accepts_bundle_or_graph(bundle: ArtifactBundle) -> None:
    graph = GroundTruthGraph(bundle)
    v_from_graph = StrictClaimVerifier(graph)
    v_from_bundle = StrictClaimVerifier(bundle)
    claim = Claim(
        claim_id="c1",
        claim_type=ClaimType.ENDPOINT,
        target="POST /orders/{order_id}/cancel",
        text="POST /orders/{order_id}/cancel exists",
    )
    assert v_from_graph.verify([claim]).passed is True
    assert v_from_bundle.verify([claim]).passed is True


def test_invalid_source_type_raises() -> None:
    with pytest.raises(TypeError):
        StrictClaimVerifier("not-a-graph")  # type: ignore[arg-type]


def test_all_eight_claim_types_valid_zero_fp(verifier: StrictClaimVerifier) -> None:
    claims = [
        Claim(
            claim_id="ep1",
            claim_type=ClaimType.ENDPOINT,
            target="POST /orders/{id}/cancel",
            text="POST /orders/{id}/cancel cancels an order",
            attributes={"handler": "cancel_order"},
        ),
        Claim(
            claim_id="ep2",
            claim_type=ClaimType.ENDPOINT,
            target="GET /orders/health",
            text="GET /orders/health checks liveness",
        ),
        Claim(
            claim_id="p1",
            claim_type=ClaimType.PARAMETER,
            target="POST /orders/{order_id}/cancel",
            text="order_id is a required integer path parameter",
            attributes={"name": "order_id", "in": "path", "required": True, "type": "int"},
        ),
        Claim(
            claim_id="p2",
            claim_type=ClaimType.PARAMETER,
            target="POST /orders/{order_id}/cancel",
            text="reason is an optional string query parameter",
            attributes={"name": "reason", "in": "query", "required": False, "type": "string"},
        ),
        Claim(
            claim_id="rs1",
            claim_type=ClaimType.RESPONSE_STATUS,
            target="POST /orders/{order_id}/cancel",
            text="POST /orders/{order_id}/cancel returns 201 and 404",
            attributes={"status_codes": [201, 404]},
        ),
        Claim(
            claim_id="rs2",
            claim_type=ClaimType.RESPONSE_STATUS,
            target="GET /orders/health",
            text="GET /orders/health defaults to 200",
            attributes={"status_code": 200},
        ),
        Claim(
            claim_id="sym1",
            claim_type=ClaimType.SYMBOL_SIGNATURE,
            target="OrderService.fetch_order",
            text="async OrderService.fetch_order(order_id, include_items) -> dict",
            attributes={
                "is_async": True,
                "param_names": ["order_id", "include_items"],
                "return_type": "dict",
            },
        ),
        Claim(
            claim_id="db1",
            claim_type=ClaimType.DB_SCHEMA,
            target="orders.user_id",
            text="orders.user_id is INTEGER NOT NULL FK users(id)",
            attributes={
                "table": "orders",
                "column": "user_id",
                "type": "INTEGER",
                "not_null": True,
                "primary_key": False,
                "unique": False,
                "foreign_key": "users.id",
            },
        ),
        Claim(
            claim_id="db2",
            claim_type=ClaimType.DB_SCHEMA,
            target="users.email",
            text="users.email is varchar(255) NOT NULL UNIQUE",
            attributes={
                "table": "users",
                "column": "email",
                "type": "varchar(255)",
                "not_null": True,
                "unique": True,
            },
        ),
        Claim(
            claim_id="idx1",
            claim_type=ClaimType.DB_INDEX,
            target="idx_orders_user_id",
            text="UNIQUE index idx_orders_user_id on orders (user_id, id)",
            attributes={
                "index_name": "idx_orders_user_id",
                "table": "orders",
                "unique": True,
                "columns": ["user_id", "id"],
            },
        ),
        Claim(
            claim_id="tm1",
            claim_type=ClaimType.TEST_METRIC,
            target="pytest_summary",
            text="23 passed, 1 failed, 1 skipped, total 25, coverage 88.05%",
            attributes={
                "passed": 23,
                "failed": 1,
                "skipped": 1,
                "total": 25,
                "coverage_pct": 88.05,  # within 0.1% tolerance of 88.0%
            },
        ),
        Claim(
            claim_id="auth1",
            claim_type=ClaimType.AUTH_GUARD,
            target="POST /orders/{order_id}/cancel",
            text="Requires get_current_user dependency",
            attributes={"auth_guard": "get_current_user"},
        ),
        Claim(
            claim_id="auth2",
            claim_type=ClaimType.AUTH_GUARD,
            target="POST /orders/{order_id}/cancel",
            text="Secured by BearerAuth",
            attributes={"auth_scheme": "BearerAuth"},
        ),
    ]

    result = verifier.verify(claims)
    assert result.passed is True
    assert result.verified_claims == len(claims)
    assert result.failed_claims == 0
    assert result.counterexamples == []
    assert result.verify_latency_ms >= 0.0


def test_endpoint_mutations_caught(verifier: StrictClaimVerifier) -> None:
    wrong_method = Claim(
        claim_id="e_method",
        claim_type=ClaimType.ENDPOINT,
        target="GET /orders/{order_id}/cancel",
        text="GET cancels an order",
    )
    missing_ep = Claim(
        claim_id="e_missing",
        claim_type=ClaimType.ENDPOINT,
        target="DELETE /orders/{order_id}/cancle",
        text="DELETE cancels an order",
    )
    wrong_handler = Claim(
        claim_id="e_handler",
        claim_type=ClaimType.ENDPOINT,
        target="POST /orders/{order_id}/cancel",
        text="Handled by wrong_fn",
        attributes={"handler": "wrong_fn"},
    )

    res = verifier.verify([wrong_method, missing_ep, wrong_handler])
    assert res.passed is False
    assert res.failed_claims == 3
    by_id = {ce.claim_id: ce for ce in res.counterexamples}

    assert by_id["e_method"].violation_type == "WRONG_HTTP_METHOD"
    assert "POST" in by_id["e_method"].ground_truth_value
    assert by_id["e_method"].file_path == "app/orders.py"
    assert by_id["e_method"].line_start > 0

    assert by_id["e_missing"].violation_type == "ENDPOINT_NOT_FOUND"
    assert "cancel" in by_id["e_missing"].nearest_valid_evidence.lower()

    assert by_id["e_handler"].violation_type == "ENDPOINT_HANDLER_MISMATCH"
    assert by_id["e_handler"].ground_truth_value == "cancel_order"


def test_parameter_mutations_caught(verifier: StrictClaimVerifier) -> None:
    missing_p = Claim(
        claim_id="p_miss",
        claim_type=ClaimType.PARAMETER,
        target="POST /orders/{order_id}/cancel",
        text="ordr_id param",
        attributes={"name": "ordr_id"},
    )
    wrong_req = Claim(
        claim_id="p_req",
        claim_type=ClaimType.PARAMETER,
        target="POST /orders/{order_id}/cancel",
        text="reason required",
        attributes={"name": "reason", "required": True},
    )
    wrong_loc = Claim(
        claim_id="p_loc",
        claim_type=ClaimType.PARAMETER,
        target="POST /orders/{order_id}/cancel",
        text="reason in header",
        attributes={"name": "reason", "in": "header"},
    )
    wrong_type = Claim(
        claim_id="p_type",
        claim_type=ClaimType.PARAMETER,
        target="POST /orders/{order_id}/cancel",
        text="order_id is string",
        attributes={"name": "order_id", "type": "string"},
    )

    res = verifier.verify([missing_p, wrong_req, wrong_loc, wrong_type])
    by_id = {ce.claim_id: ce for ce in res.counterexamples}
    assert by_id["p_miss"].violation_type == "PARAMETER_NOT_FOUND"
    assert "order_id" in by_id["p_miss"].nearest_valid_evidence
    assert by_id["p_req"].violation_type == "PARAMETER_REQUIRED_MISMATCH"
    assert by_id["p_loc"].violation_type == "PARAMETER_LOCATION_MISMATCH"
    assert by_id["p_type"].violation_type == "PARAMETER_TYPE_MISMATCH"


def test_response_status_mutation_caught(verifier: StrictClaimVerifier) -> None:
    bad_status = Claim(
        claim_id="rs_bad",
        claim_type=ClaimType.RESPONSE_STATUS,
        target="POST /orders/{order_id}/cancel",
        text="returns 200",
        attributes={"status_code": 200},
    )
    bad_default = Claim(
        claim_id="rs_def",
        claim_type=ClaimType.RESPONSE_STATUS,
        target="GET /orders/health",
        text="returns 204",
        attributes={"status_code": 204},
    )
    res = verifier.verify([bad_status, bad_default])
    by_id = {ce.claim_id: ce for ce in res.counterexamples}
    assert by_id["rs_bad"].violation_type == "STATUS_CODE_MISMATCH"
    assert "201" in by_id["rs_bad"].ground_truth_value
    assert by_id["rs_def"].violation_type == "STATUS_CODE_MISMATCH"
    assert "200" in by_id["rs_def"].ground_truth_value


def test_symbol_signature_mutations_caught(verifier: StrictClaimVerifier) -> None:
    missing = Claim(
        claim_id="s_miss",
        claim_type=ClaimType.SYMBOL_SIGNATURE,
        target="OrderService.fetc_order",
        text="missing symbol",
    )
    wrong_async = Claim(
        claim_id="s_async",
        claim_type=ClaimType.SYMBOL_SIGNATURE,
        target="OrderService.fetch_order",
        text="sync method",
        attributes={"is_async": False},
    )
    wrong_params = Claim(
        claim_id="s_params",
        claim_type=ClaimType.SYMBOL_SIGNATURE,
        target="OrderService.fetch_order",
        text="wrong params",
        attributes={"param_names": ["order_id"]},
    )
    wrong_ret = Claim(
        claim_id="s_ret",
        claim_type=ClaimType.SYMBOL_SIGNATURE,
        target="OrderService.fetch_order",
        text="returns list",
        attributes={"return_type": "list"},
    )
    res = verifier.verify([missing, wrong_async, wrong_params, wrong_ret])
    by_id = {ce.claim_id: ce for ce in res.counterexamples}
    assert by_id["s_miss"].violation_type == "SYMBOL_NOT_FOUND"
    assert "fetch_order" in by_id["s_miss"].nearest_valid_evidence
    assert by_id["s_async"].violation_type == "SYMBOL_ASYNC_MISMATCH"
    assert by_id["s_params"].violation_type == "SYMBOL_PARAMS_MISMATCH"
    assert by_id["s_ret"].violation_type == "SYMBOL_RETURN_TYPE_MISMATCH"


def test_db_schema_mutations_caught(verifier: StrictClaimVerifier) -> None:
    bad_tbl = Claim(
        claim_id="t_miss",
        claim_type=ClaimType.DB_SCHEMA,
        target="ordres.id",
        text="typo table",
    )
    bad_col = Claim(
        claim_id="c_miss",
        claim_type=ClaimType.DB_SCHEMA,
        target="orders.total_cent",
        text="typo column",
    )
    bad_type = Claim(
        claim_id="c_type",
        claim_type=ClaimType.DB_SCHEMA,
        target="orders.id",
        text="wrong col type",
        attributes={"type": "VARCHAR(32)"},
    )
    bad_nn = Claim(
        claim_id="c_nn",
        claim_type=ClaimType.DB_SCHEMA,
        target="orders.notes",
        text="wrong not_null",
        attributes={"not_null": True},
    )
    bad_fk = Claim(
        claim_id="c_fk",
        claim_type=ClaimType.DB_SCHEMA,
        target="orders.user_id",
        text="wrong fk target",
        attributes={"foreign_key": "accounts.id"},
    )
    res = verifier.verify([bad_tbl, bad_col, bad_type, bad_nn, bad_fk])
    by_id = {ce.claim_id: ce for ce in res.counterexamples}
    assert by_id["t_miss"].violation_type == "TABLE_NOT_FOUND"
    assert "orders" in by_id["t_miss"].nearest_valid_evidence
    assert by_id["c_miss"].violation_type == "COLUMN_NOT_FOUND"
    assert "total_cents" in by_id["c_miss"].nearest_valid_evidence
    assert by_id["c_type"].violation_type == "COLUMN_TYPE_MISMATCH"
    assert by_id["c_nn"].violation_type == "CONSTRAINT_MISMATCH"
    assert by_id["c_fk"].violation_type == "FOREIGN_KEY_MISMATCH"


def test_db_index_mutations_caught(verifier: StrictClaimVerifier) -> None:
    missing = Claim(
        claim_id="i_miss",
        claim_type=ClaimType.DB_INDEX,
        target="idx_orders_usr_id",
        text="typo index",
    )
    wrong_tbl = Claim(
        claim_id="i_tbl",
        claim_type=ClaimType.DB_INDEX,
        target="idx_orders_user_id",
        text="wrong table",
        attributes={"table": "users"},
    )
    wrong_uq = Claim(
        claim_id="i_uq",
        claim_type=ClaimType.DB_INDEX,
        target="idx_orders_user_id",
        text="not unique",
        attributes={"unique": False},
    )
    wrong_order = Claim(
        claim_id="i_order",
        claim_type=ClaimType.DB_INDEX,
        target="idx_orders_user_id",
        text="swapped column order",
        attributes={"columns": ["id", "user_id"]},
    )
    res = verifier.verify([missing, wrong_tbl, wrong_uq, wrong_order])
    by_id = {ce.claim_id: ce for ce in res.counterexamples}
    assert by_id["i_miss"].violation_type == "INDEX_NOT_FOUND"
    assert "idx_orders_user_id" in by_id["i_miss"].nearest_valid_evidence
    assert by_id["i_tbl"].violation_type == "INDEX_TABLE_MISMATCH"
    assert by_id["i_uq"].violation_type == "INDEX_UNIQUE_MISMATCH"
    assert by_id["i_order"].violation_type == "INDEX_COLUMNS_MISMATCH"


def test_test_metric_mutations_caught(verifier: StrictClaimVerifier) -> None:
    bad_passed = Claim(
        claim_id="m_pass",
        claim_type=ClaimType.TEST_METRIC,
        target="pytest_summary",
        text="25 passed",
        attributes={"passed": 25},
    )
    bad_cov = Claim(
        claim_id="m_cov",
        claim_type=ClaimType.TEST_METRIC,
        target="pytest_summary",
        text="92% coverage",
        attributes={"coverage_pct": 92.0},
    )
    res = verifier.verify([bad_passed, bad_cov])
    by_id = {ce.claim_id: ce for ce in res.counterexamples}
    assert by_id["m_pass"].violation_type == "TEST_COUNT_MISMATCH"
    assert by_id["m_pass"].ground_truth_value == "passed=23"
    assert by_id["m_cov"].violation_type == "COVERAGE_MISMATCH"
    assert "88.0%" in by_id["m_cov"].ground_truth_value


def test_auth_guard_mutations_caught(verifier: StrictClaimVerifier) -> None:
    wrong_guard = Claim(
        claim_id="a_wrong",
        claim_type=ClaimType.AUTH_GUARD,
        target="POST /orders/{order_id}/cancel",
        text="guarded by verify_admin",
        attributes={"auth_guard": "verify_admin"},
    )
    claimed_public = Claim(
        claim_id="a_pub",
        claim_type=ClaimType.AUTH_GUARD,
        target="POST /orders/{order_id}/cancel",
        text="public endpoint",
        attributes={"required": False},
    )
    missing_guard = Claim(
        claim_id="a_miss",
        claim_type=ClaimType.AUTH_GUARD,
        target="GET /orders/health",
        text="requires auth",
        attributes={"auth_guard": "get_current_user"},
    )
    res = verifier.verify([wrong_guard, claimed_public, missing_guard])
    by_id = {ce.claim_id: ce for ce in res.counterexamples}
    assert by_id["a_wrong"].violation_type == "AUTH_GUARD_MISMATCH"
    assert "get_current_user" in by_id["a_wrong"].ground_truth_value
    assert by_id["a_pub"].violation_type == "AUTH_GUARD_MISMATCH"
    assert by_id["a_miss"].violation_type == "AUTH_GUARD_MISSING"
