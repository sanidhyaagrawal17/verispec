"""Tests for AST, OpenAPI, SQL DDL, pytest log, and git diff ground-truth extractors."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from verispec.ground_truth import (
    extract_all_log_facts,
    extract_git_diff_facts,
    extract_openapi_facts,
    extract_pytest_facts,
    extract_python_facts,
    extract_sql_facts,
)
from verispec.schemas import Claim, ClaimType


def test_schemas_are_immutable() -> None:
    claim = Claim(
        claim_id="c1",
        claim_type=ClaimType.ENDPOINT,
        text="POST /api/v1/orders creates an order",
        target="POST /api/v1/orders",
        attributes={"method": "POST", "path": "/api/v1/orders"},
    )
    with pytest.raises(ValidationError):
        claim.text = "mutated"  # type: ignore[misc]


def test_ast_extractor_nested_routers_and_async_depends() -> None:
    source = """
from fastapi import APIRouter, Depends, FastAPI, status

app = FastAPI()
v1_router = APIRouter(prefix="/api/v1")
orders_router = APIRouter(prefix="/orders")

def require_user():
    return {"sub": "u1"}

def require_admin():
    return {"role": "admin"}

@orders_router.post(
    "/",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_admin)],
)
async def create_order(
    customer_id: str,
    amount: float = 0.0,
    user: dict = Depends(require_user),
) -> dict:
    return {"customer_id": customer_id, "amount": amount, "by": user["sub"]}

class OrderService:
    async def cancel_order(self, order_id: int, reason: str | None = None) -> bool:
        return True

v1_router.include_router(orders_router)
app.include_router(v1_router)
"""
    facts = extract_python_facts({"app/orders.py": source})
    by_kind = {}
    for f in facts:
        by_kind.setdefault(f.kind, []).append(f)

    # Check route with resolved nested prefix
    routes = by_kind["route"]
    assert len(routes) == 1
    route = routes[0]
    assert route.key == "POST /api/v1/orders"
    assert route.attributes["status_code"] == 201
    assert route.attributes["is_async"] is True
    assert "require_admin" in route.attributes["auth_guards"]
    assert "require_user" in route.attributes["auth_guards"]

    # Check auth guard fact
    guards = by_kind["auth_guard"]
    assert len(guards) == 1
    assert "require_admin" in guards[0].attributes["auth_guards"]
    assert "require_user" in guards[0].attributes["auth_guards"]

    # Check symbols including class method
    sym_keys = {s.key for s in by_kind["python_symbol"]}
    assert "create_order" in sym_keys
    assert "OrderService.cancel_order" in sym_keys

    cancel_sym = next(s for s in by_kind["python_symbol"] if s.key == "OrderService.cancel_order")
    assert cancel_sym.attributes["is_async"] is True
    assert cancel_sym.attributes["return_type"] == "bool"
    assert cancel_sym.attributes["param_names"] == ["self", "order_id", "reason"]


def test_ast_extractor_flask_and_syntax_error() -> None:
    flask_src = """
from flask import Flask
app = Flask(__name__)

@app.route("/health", methods=["GET", "HEAD"])
def healthcheck() -> str:
    return "ok"
"""
    facts = extract_python_facts({"web.py": flask_src, "broken.py": "def oops(:\n    pass"})
    route_keys = {f.key for f in facts if f.kind == "route"}
    assert "GET /health" in route_keys
    assert "HEAD /health" in route_keys

    errors = [f for f in facts if f.kind == "python_parse_error"]
    assert len(errors) == 1
    assert errors[0].file_path == "broken.py"


def test_openapi_extractor_full_spec() -> None:
    spec = """
openapi: 3.0.3
info:
  title: Orders API
  version: "1.0"
components:
  securitySchemes:
    bearerAuth:
      type: http
      scheme: bearer
      bearerFormat: JWT
  schemas:
    OrderResponse:
      type: object
      properties:
        order_id:
          type: string
        status:
          type: string
paths:
  /api/v1/orders/{order_id}:
    get:
      operationId: getOrder
      security:
        - bearerAuth: []
      parameters:
        - name: order_id
          in: path
          required: true
          schema:
            type: string
        - name: include_items
          in: query
          required: false
          schema:
            type: boolean
      responses:
        "200":
          description: OK
          content:
            application/json:
              schema:
                $ref: "#/components/schemas/OrderResponse"
        "404":
          description: Not found
"""
    facts = extract_openapi_facts(spec)
    sec_facts = [f for f in facts if f.kind == "openapi_security"]
    assert len(sec_facts) == 1
    assert sec_facts[0].key == "bearerAuth"
    assert sec_facts[0].attributes["bearer_format"] == "JWT"

    ep_facts = [f for f in facts if f.kind == "openapi_endpoint"]
    assert len(ep_facts) == 1
    ep = ep_facts[0]
    assert ep.key == "GET /api/v1/orders/{order_id}"
    assert ep.attributes["param_names"] == ["order_id", "include_items"]
    assert ep.attributes["status_codes"] == ["200", "404"]
    assert ep.attributes["response_schemas"]["200"] == {
        "order_id": "string",
        "status": "string",
    }
    assert ep.attributes["security"] == ["bearerAuth"]


def test_openapi_extractor_missing_and_malformed_yaml() -> None:
    assert extract_openapi_facts("") == []
    assert extract_openapi_facts("   \n  ") == []

    bad = extract_openapi_facts("paths:\n  /orders:\n    get: [unclosed")
    assert len(bad) == 1
    assert bad[0].kind == "openapi_parse_error"

    scalar = extract_openapi_facts("just a string")
    assert scalar == []


def test_sql_extractor_tables_constraints_and_composite_indexes() -> None:
    ddl = """
-- Users table
CREATE TABLE public.users (
    id BIGSERIAL PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    created_at TIMESTAMP NOT NULL
);

/* Orders table */
CREATE TABLE IF NOT EXISTS orders (
    id UUID PRIMARY KEY,
    user_id BIGINT NOT NULL,
    status VARCHAR(32) NOT NULL,
    total_cents INTEGER NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id)
);

CREATE INDEX idx_orders_user_status ON orders (user_id, status DESC);
CREATE UNIQUE INDEX IF NOT EXISTS uidx_users_email ON public.users (email);
"""
    facts = extract_sql_facts(ddl)
    tables = {f.key: f for f in facts if f.kind == "sql_table"}
    indexes = {f.key: f for f in facts if f.kind == "sql_index"}

    assert set(tables.keys()) == {"users", "orders"}
    assert "email" in tables["users"].attributes["columns"]
    assert tables["users"].attributes["columns"]["email"]["not_null"] is True
    assert tables["users"].attributes["columns"]["email"]["unique"] is True
    assert tables["orders"].attributes["foreign_keys"] == [
        {"column": "user_id", "references_table": "users", "references_column": "id"}
    ]

    assert set(indexes.keys()) == {"idx_orders_user_status", "uidx_users_email"}
    comp = indexes["idx_orders_user_status"]
    assert comp.attributes["table"] == "orders"
    assert comp.attributes["columns"] == ["user_id", "status"]
    assert comp.attributes["unique"] is False

    uniq = indexes["uidx_users_email"]
    assert uniq.attributes["unique"] is True
    assert uniq.attributes["columns"] == ["email"]


def test_pytest_and_git_diff_extractors() -> None:
    pytest_log = """
collected 42 items

tests/test_api.py .......................................... [100%]

---------- coverage: platform win32, python 3.12.10 -----------
Name                Stmts   Miss  Cover
---------------------------------------
src/orders.py          80      8    90%
TOTAL                 120     12    90%
============== 40 passed, 1 failed, 1 skipped, 0 errors in 1.24s ==============
"""
    git_diff = """
diff --git a/app/orders.py b/app/orders.py
index 1111111..2222222 100644
--- a/app/orders.py
+++ b/app/orders.py
@@ -10,4 +10,6 @@
-def legacy_calc(x):
-    return x
+async def create_order(payload: dict) -> dict:
+    return payload
"""
    p_facts = extract_pytest_facts(pytest_log)
    assert len(p_facts) == 1
    assert p_facts[0].attributes["passed"] == 40
    assert p_facts[0].attributes["failed"] == 1
    assert p_facts[0].attributes["skipped"] == 1
    assert p_facts[0].attributes["errors"] == 0
    assert p_facts[0].attributes["coverage_pct"] == 90.0

    d_facts = extract_git_diff_facts(git_diff)
    assert len(d_facts) == 1
    assert d_facts[0].key == "app/orders.py"
    assert d_facts[0].attributes["added_functions"] == ["create_order"]
    assert d_facts[0].attributes["removed_functions"] == ["legacy_calc"]

    combined = extract_all_log_facts(pytest_log, git_diff)
    assert len(combined) == 2
