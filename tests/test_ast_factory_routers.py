"""Tests for cross-file routers, factories, multi-mounts, router dependencies, and imperative routes."""

from __future__ import annotations

from pathlib import Path

from verispec.ground_truth.ast_extractor import extract_python_facts


def test_cross_file_fastapi_create_app_with_dependencies_and_nested_chain() -> None:
    items_src = """
from fastapi import APIRouter, Depends

def require_item_scope():
    return True

items_router = APIRouter(prefix="/items", dependencies=[Depends(require_item_scope)])

@items_router.get("/{item_id}")
async def get_item(item_id: str) -> dict:
    return {"id": item_id}
"""
    billing_src = """
from fastapi import APIRouter
from .items import items_router

router = APIRouter(prefix="/billing")
router.include_router(items_router)

@router.post("/invoices", status_code=201)
async def create_invoice(amount: float) -> dict:
    return {"amount": amount}
"""
    app_src = """
from fastapi import Depends, FastAPI
from billing.routes import router as billing_router

def require_jwt():
    return {"sub": "u1"}

def create_app() -> FastAPI:
    app = FastAPI()
    app.include_router(billing_router, prefix="/api/v1", dependencies=[Depends(require_jwt)])
    return app
"""
    facts = extract_python_facts(
        {
            "billing/items.py": items_src,
            "billing/routes.py": billing_src,
            "app/main.py": app_src,
        }
    )
    routes = {f.key: f for f in facts if f.kind == "route"}
    guards = {f.key: f for f in facts if f.kind == "auth_guard"}

    assert "POST /api/v1/billing/invoices" in routes
    inv = routes["POST /api/v1/billing/invoices"]
    assert inv.attributes["status_code"] == 201
    assert "require_jwt" in inv.attributes["auth_guards"]
    assert "AUTH POST /api/v1/billing/invoices" in guards

    assert "GET /api/v1/billing/items/{item_id}" in routes
    item_route = routes["GET /api/v1/billing/items/{item_id}"]
    assert "require_jwt" in item_route.attributes["auth_guards"]
    assert "require_item_scope" in item_route.attributes["auth_guards"]
    assert "AUTH GET /api/v1/billing/items/{item_id}" in guards


def test_cross_file_attribute_style_import_and_include_router() -> None:
    billing_src = """
from fastapi import APIRouter

router = APIRouter(prefix="/billing")

@router.get("/balance")
def get_balance() -> dict:
    return {"balance": 0}
"""
    main_src = """
from fastapi import FastAPI
import billing.routes as br

app = FastAPI()
app.include_router(br.router, prefix="/api")
"""
    facts = extract_python_facts(
        {
            "billing/routes.py": billing_src,
            "main.py": main_src,
        }
    )
    route_keys = {f.key for f in facts if f.kind == "route"}
    assert "GET /api/billing/balance" in route_keys


def test_multi_mount_router_emits_distinct_paths() -> None:
    users_src = """
from fastapi import APIRouter

users_router = APIRouter(prefix="/users")

@users_router.get("/{user_id}")
def get_user(user_id: int) -> dict:
    return {"id": user_id}
"""
    main_src = """
from fastapi import FastAPI
from users.routes import users_router

API_V1 = "/v1"
API_V2 = "/v2"

def create_app() -> FastAPI:
    app = FastAPI()
    app.include_router(users_router, prefix=API_V1)
    app.include_router(users_router, prefix=API_V2)
    return app
"""
    facts = extract_python_facts(
        {
            "users/routes.py": users_src,
            "main.py": main_src,
        }
    )
    route_keys = sorted(f.key for f in facts if f.kind == "route")
    assert route_keys == ["GET /v1/users/{user_id}", "GET /v2/users/{user_id}"]


def test_cross_file_flask_blueprint_in_create_app() -> None:
    orders_src = """
from flask import Blueprint

orders_bp = Blueprint("orders", __name__, url_prefix="/orders")

@orders_bp.route("/list", methods=["GET"])
def list_orders():
    return []
"""
    app_src = """
from flask import Flask
from orders.views import orders_bp

def create_app():
    app = Flask(__name__)
    app.register_blueprint(orders_bp, url_prefix="/api")
    return app
"""
    facts = extract_python_facts(
        {
            "orders/views.py": orders_src,
            "app.py": app_src,
        }
    )
    route_keys = {f.key for f in facts if f.kind == "route"}
    assert "GET /api/orders/list" in route_keys


def test_imperative_add_url_rule_and_add_api_route() -> None:
    flask_src = """
from flask import Blueprint, Flask

bp = Blueprint("admin", __name__, url_prefix="/admin")

def ping_view() -> str:
    return "pong"

def create_app():
    app = Flask(__name__)

    def health_view() -> str:
        return "ok"

    app.add_url_rule("/health", "health", health_view, methods=["GET", "HEAD"])
    bp.add_url_rule("/ping", view_func=ping_view, methods=["GET"])
    app.register_blueprint(bp, url_prefix="/api")
    return app
"""
    fastapi_src = """
from fastapi import Depends, FastAPI

def require_admin():
    return {"role": "admin"}

async def get_metrics(verbose: bool = False) -> dict:
    return {"verbose": verbose}

def create_app() -> FastAPI:
    app = FastAPI()
    app.add_api_route(
        "/metrics",
        get_metrics,
        methods=["GET"],
        status_code=200,
        dependencies=[Depends(require_admin)],
    )
    app.add_api_route("/external", unknown_handler, methods=["POST"])
    return app
"""
    facts = extract_python_facts(
        {
            "flask_app.py": flask_src,
            "fastapi_app.py": fastapi_src,
        }
    )
    routes = {f.key: f for f in facts if f.kind == "route"}
    guards = {f.key: f for f in facts if f.kind == "auth_guard"}

    assert "GET /health" in routes
    assert "HEAD /health" in routes
    assert routes["GET /health"].attributes["handler"] == "health_view"
    assert routes["GET /health"].attributes["return_type"] == "str"

    assert "GET /api/admin/ping" in routes
    assert routes["GET /api/admin/ping"].attributes["handler"] == "ping_view"

    assert "GET /metrics" in routes
    metrics = routes["GET /metrics"]
    assert metrics.attributes["handler"] == "get_metrics"
    assert metrics.attributes["is_async"] is True
    assert metrics.attributes["status_code"] == 200
    assert metrics.attributes["return_type"] == "dict"
    assert [p["name"] for p in metrics.attributes["params"]] == ["verbose"]
    assert "require_admin" in metrics.attributes["auth_guards"]
    assert "AUTH GET /metrics" in guards

    assert "POST /external" in routes
    assert routes["POST /external"].attributes["handler"] == "unknown_handler"
    assert routes["POST /external"].attributes["params"] == []


def test_router_cycle_safety() -> None:
    source = """
from fastapi import APIRouter

r1 = APIRouter(prefix="/a")
r2 = APIRouter(prefix="/b")

r1.include_router(r2)
r2.include_router(r1)

@r1.get("/ping")
def ping():
    return "pong"
"""
    facts = extract_python_facts({"cycle.py": source})
    routes = [f for f in facts if f.kind == "route"]
    assert len(routes) == 1
    path = routes[0].attributes["path"]
    assert path.endswith("/ping")
    segments = [seg for seg in path.split("/") if seg]
    assert segments.count("a") <= 1, f"Prefix '/a' duplicated in {path}"
    assert segments.count("b") <= 1, f"Prefix '/b' duplicated in {path}"
    assert path == "/b/a/ping"


def test_same_file_factory_routers_do_not_collide() -> None:
    source = """
from fastapi import APIRouter

def make_a() -> APIRouter:
    router = APIRouter(prefix="/a")

    @router.get("/items")
    def get_items() -> list:
        return []

    return router

def make_b() -> APIRouter:
    router = APIRouter(prefix="/b")

    @router.get("/other")
    def get_other() -> dict:
        return {}

    return router
"""
    facts = extract_python_facts({"factories.py": source})
    route_keys = sorted(f.key for f in facts if f.kind == "route")
    assert route_keys == ["GET /a/items", "GET /b/other"]


def test_verispec_own_app_factory_self_test() -> None:
    app_path = Path(__file__).resolve().parents[1] / "src" / "verispec" / "api" / "app.py"
    source = app_path.read_text(encoding="utf-8")
    facts = extract_python_facts({"src/verispec/api/app.py": source})
    routes = [f for f in facts if f.kind == "route"]
    assert len(routes) >= 20, f"Expected >= 20 FastAPI routes in app.py, got {len(routes)}"
