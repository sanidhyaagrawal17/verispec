"""Tests for NetworkX GroundTruthGraph and ContextConeSlicer token reduction & recall."""

from __future__ import annotations

from verispec.ground_truth import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim, ClaimType


def _build_10_file_bundle() -> ArtifactBundle:
    python_files = {
        "app/orders.py": """
from fastapi import APIRouter, Depends, status

orders_router = APIRouter(prefix="/api/v1/orders")

def require_auth():
    return {"user": "ok"}

@orders_router.post("/", status_code=status.HTTP_201_CREATED)
async def create_order(customer_id: str, total_cents: int, auth=Depends(require_auth)) -> dict:
    # Inserts a row into the orders table
    return {"table": "orders", "customer_id": customer_id, "total_cents": total_cents}

async def archive_order(order_id: str) -> bool:
    return True
""",
        "app/users.py": """
from fastapi import APIRouter

users_router = APIRouter(prefix="/api/v1/users")

@users_router.get("/{user_id}")
async def get_user(user_id: str) -> dict:
    # Reads from users table
    return {"table": "users", "id": user_id}

async def deactivate_user(user_id: str) -> bool:
    return True
""",
        "app/billing.py": """
from fastapi import APIRouter

billing_router = APIRouter(prefix="/api/v1/billing")

@billing_router.post("/invoices")
async def create_invoice(account_id: str, amount_cents: int) -> dict:
    # Inserts into invoices table
    return {"table": "invoices", "account_id": account_id, "amount_cents": amount_cents}

async def void_invoice(invoice_id: str) -> bool:
    return True
""",
        "app/inventory.py": """
from fastapi import APIRouter

inventory_router = APIRouter(prefix="/api/v1/inventory")

@inventory_router.get("/items/{sku}")
async def get_inventory_item(sku: str) -> dict:
    # Reads inventory_items table
    return {"table": "inventory_items", "sku": sku}

async def reserve_stock(sku: str, qty: int) -> bool:
    return True
""",
        "app/shipping.py": """
from fastapi import APIRouter

shipping_router = APIRouter(prefix="/api/v1/shipping")

@shipping_router.post("/shipments")
async def create_shipment(order_ref: str, carrier: str) -> dict:
    # Inserts into shipments table
    return {"table": "shipments", "order_ref": order_ref, "carrier": carrier}

async def track_shipment(tracking_no: str) -> str:
    return "in_transit"
""",
        "app/notifications.py": """
from fastapi import APIRouter

notif_router = APIRouter(prefix="/api/v1/notifications")

@notif_router.post("/send")
async def send_notification(channel: str, recipient: str, body: str) -> dict:
    # Inserts into notifications table
    return {"table": "notifications", "channel": channel}

async def digest_notifications(user_id: str) -> list:
    return []
""",
        "app/analytics.py": """
from fastapi import APIRouter

analytics_router = APIRouter(prefix="/api/v1/analytics")

@analytics_router.get("/events")
async def list_events(window_days: int = 7) -> list:
    # Queries analytics_events table
    return [{"table": "analytics_events", "window": window_days}]

async def rollup_daily_metrics(day: str) -> int:
    return 0
""",
        "app/webhooks.py": """
from fastapi import APIRouter

webhooks_router = APIRouter(prefix="/api/v1/webhooks")

@webhooks_router.post("/deliver")
async def deliver_webhook(endpoint_url: str, event_type: str) -> dict:
    # Records into webhook_deliveries table
    return {"table": "webhook_deliveries", "event_type": event_type}

async def retry_failed_webhooks(limit: int = 50) -> int:
    return 0
""",
        "app/reports.py": """
from fastapi import APIRouter

reports_router = APIRouter(prefix="/api/v1/reports")

@reports_router.get("/exports/{report_id}")
async def get_report(report_id: str) -> dict:
    # Queries report_exports table
    return {"table": "report_exports", "report_id": report_id}

async def purge_old_reports(days: int = 30) -> int:
    return 0
""",
        "app/audit.py": """
from fastapi import APIRouter

audit_router = APIRouter(prefix="/api/v1/audit")

@audit_router.get("/logs")
async def list_audit_logs(actor: str = "") -> list:
    # Queries audit_logs table
    return [{"table": "audit_logs", "actor": actor}]

async def verify_audit_chain() -> bool:
    return True
""",
    }

    openapi_yaml = """
openapi: 3.0.3
info:
  title: Commerce Platform
  version: "1.0"
paths:
  /api/v1/orders:
    post:
      responses:
        "201":
          description: Created
        "401":
          description: Unauthorized
  /api/v1/users/{user_id}:
    get:
      responses:
        "200":
          description: OK
  /api/v1/billing/invoices:
    post:
      responses:
        "201":
          description: Created
  /api/v1/inventory/items/{sku}:
    get:
      responses:
        "200":
          description: OK
  /api/v1/shipping/shipments:
    post:
      responses:
        "201":
          description: Created
  /api/v1/notifications/send:
    post:
      responses:
        "202":
          description: Accepted
  /api/v1/analytics/events:
    get:
      responses:
        "200":
          description: OK
  /api/v1/webhooks/deliver:
    post:
      responses:
        "200":
          description: OK
  /api/v1/reports/exports/{report_id}:
    get:
      responses:
        "200":
          description: OK
  /api/v1/audit/logs:
    get:
      responses:
        "200":
          description: OK
"""

    sql_ddl = """
CREATE TABLE orders (
    id UUID PRIMARY KEY,
    customer_id VARCHAR(64) NOT NULL,
    total_cents INTEGER NOT NULL,
    status VARCHAR(32) NOT NULL
);
CREATE INDEX idx_orders_customer_status ON orders (customer_id, status);

CREATE TABLE users (id UUID PRIMARY KEY, email VARCHAR(255) NOT NULL UNIQUE);
CREATE INDEX idx_users_email ON users (email);

CREATE TABLE invoices (id UUID PRIMARY KEY, account_id VARCHAR(64) NOT NULL, amount_cents INTEGER NOT NULL);
CREATE INDEX idx_invoices_account ON invoices (account_id);

CREATE TABLE inventory_items (sku VARCHAR(64) PRIMARY KEY, qty INTEGER NOT NULL);
CREATE TABLE shipments (id UUID PRIMARY KEY, order_ref VARCHAR(64) NOT NULL, carrier VARCHAR(32) NOT NULL);
CREATE TABLE notifications (id UUID PRIMARY KEY, channel VARCHAR(32) NOT NULL, recipient VARCHAR(255) NOT NULL);
CREATE TABLE analytics_events (id UUID PRIMARY KEY, event_type VARCHAR(64) NOT NULL);
CREATE TABLE webhook_deliveries (id UUID PRIMARY KEY, endpoint_url TEXT NOT NULL, event_type VARCHAR(64) NOT NULL);
CREATE TABLE report_exports (id UUID PRIMARY KEY, report_type VARCHAR(64) NOT NULL);
CREATE TABLE audit_logs (id UUID PRIMARY KEY, actor VARCHAR(128) NOT NULL, action VARCHAR(64) NOT NULL);
"""

    pytest_log = "TOTAL 340 34 90%\n=== 48 passed, 0 failed, 2 skipped in 1.12s ==="
    return ArtifactBundle(
        repo_id="commerce-10-file",
        python_files=python_files,
        openapi_yaml=openapi_yaml,
        sql_ddl=sql_ddl,
        pytest_log=pytest_log,
    )


def test_slicer_token_reduction_and_recall_on_10_file_repo() -> None:
    bundle = _build_10_file_bundle()
    gt_graph = GroundTruthGraph(bundle)
    slicer = ContextConeSlicer(gt_graph)

    claims = [
        Claim(
            claim_id="c_order_ep",
            claim_type=ClaimType.ENDPOINT,
            text="POST /api/v1/orders creates a new order returning HTTP 201",
            target="POST /api/v1/orders",
            attributes={"method": "POST", "path": "/api/v1/orders", "status_codes": [201]},
        ),
        Claim(
            claim_id="c_order_idx",
            claim_type=ClaimType.DB_INDEX,
            text="orders has composite index idx_orders_customer_status on (customer_id, status)",
            target="idx_orders_customer_status",
            attributes={"index_name": "idx_orders_customer_status", "table": "orders"},
        ),
    ]

    sliced = slicer.slice_for_claims(claims, max_hops=2)

    assert sliced.token_reduction_pct >= 65.0, (
        f"Expected >= 65% reduction, got {sliced.token_reduction_pct}% "
        f"({sliced.sliced_token_estimate}/{sliced.full_token_estimate})"
    )
    assert sliced.slice_latency_ms >= 0.0

    # Verify 100% recall of required ground-truth facts
    included_facts = [gt_graph.facts[fid] for fid in sliced.included_fact_ids]
    included_keys = {f.key for f in included_facts}
    included_kinds = {f.kind for f in included_facts}

    assert "POST /api/v1/orders" in included_keys
    assert "create_order" in included_keys
    assert "AUTH POST /api/v1/orders" in included_keys
    assert "orders" in included_keys
    assert "idx_orders_customer_status" in included_keys
    assert "openapi_endpoint" in included_kinds

    # Verify unrelated domains are excluded
    assert "users" not in included_keys
    assert "invoices" not in included_keys
    assert "audit_logs" not in included_keys


def test_slicer_handles_empty_bundle() -> None:
    gt_graph = GroundTruthGraph(ArtifactBundle(repo_id="empty"))
    slicer = ContextConeSlicer(gt_graph)
    sliced = slicer.slice_for_claims(
        [
            Claim(
                claim_id="c_empty",
                claim_type=ClaimType.TEST_METRIC,
                text="All tests pass",
                target="pytest_passed",
            )
        ]
    )
    assert sliced.included_fact_ids == []
    assert sliced.full_token_estimate == 0
    assert sliced.token_reduction_pct == 0.0
