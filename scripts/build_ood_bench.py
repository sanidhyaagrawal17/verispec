"""Build and verify the hand-authored OOD Human-PR Stress Test benchmark.

Zero imports from verispec.bench.generator. Every scenario across 12 unseen
domains is hand-authored with realistic multi-file Python code, OpenAPI 3.0
YAML, SQL DDL, pytest logs, git diffs, and informal human-written PR claim
prose.

When executed, this script:
  1. Builds GroundTruthGraph + StrictClaimVerifier for all 24 scenarios.
  2. Asserts all 20 failing scenarios fail initially on their exact declared
     expected_failing_claim_ids, and that their ground_truth_claims pass with
     zero violations.
  3. Asserts all 4 clean-control scenarios pass initially with zero violations.
  4. Asserts zero domain overlap and zero repo_id overlap against
     data/verispec_bench.jsonl.
  5. Prints claim-type coverage and average ContextConeSlicer token reduction.
  6. Writes D:\\verispec\\data\\verispec_ood_human_bench.jsonl.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim, ClaimType
from verispec.verifier.engine import StrictClaimVerifier

BENCH_PATH = ROOT / "data" / "verispec_bench.jsonl"
OUT_PATH = ROOT / "data" / "verispec_ood_human_bench.jsonl"

OOD_DOMAINS = (
    "saas_billing",
    "ehr_triage",
    "ci_artifact_registry",
    "collab_docs",
    "oauth2_idp",
    "ml_feature_store",
    "ecommerce_checkout",
    "k8s_operator",
    "notification_hub",
    "payroll_tax",
    "video_transcoder",
    "cdn_edge_routing",
)


def _aux_modules(domain: str, entities: list[str]) -> dict[str, str]:
    """Realistic boilerplate helper/worker/config modules unrelated to the PR claims."""
    files: dict[str, str] = {}
    for i, name in enumerate(entities, start=1):
        subdir = "app/lib" if i % 2 == 1 else "app/jobs"
        path = f"{subdir}/{name}.py"
        cls_name = "".join(part.capitalize() for part in name.split("_"))
        files[path] = (
            f'"""{domain} helper module: {name}."""\n'
            "from __future__ import annotations\n"
            "import logging\n"
            "from dataclasses import dataclass\n\n"
            f'logger = logging.getLogger("{domain}.{name}")\n\n'
            "@dataclass(frozen=True)\n"
            f"class {cls_name}Config:\n"
            f'    component: str = "{name}"\n'
            f"    batch_size: int = {16 * i}\n"
            f"    timeout_ms: int = {250 * i}\n"
            "    enabled: bool = True\n\n"
            f"def normalize_{name}_key(raw: str, prefix: str = \"{domain[:4]}\") -> str:\n"
            '    cleaned = "_".join(raw.strip().lower().split())\n'
            '    return f"{prefix}:{cleaned}"\n\n'
            f"def summarize_{name}_window(values: list[float]) -> dict[str, float]:\n"
            "    if not values:\n"
            '        return {"count": 0.0, "mean": 0.0, "max": 0.0}\n'
            "    total = sum(values)\n"
            '    return {"count": float(len(values)), "mean": round(total / len(values), 3), "max": max(values)}\n\n'
            f"def format_{name}_alert(subject: str, code: int) -> str:\n"
            f'    logger.debug("formatting alert for %s", subject)\n'
            f'    return f"[{name}] {{subject}} (code={{code}})"\n'
        )
    return files


def _claim(
    cid: str,
    ctype: str,
    text: str,
    target: str,
    attrs: dict[str, Any],
    span: str,
) -> dict[str, Any]:
    return {
        "claim_id": cid,
        "claim_type": ctype,
        "text": text,
        "target": target,
        "attributes": attrs,
        "source_span": span,
    }


def _openapi_base(title: str, version: str, schemes: dict[str, dict[str, Any]], paths_yaml: str) -> str:
    sec_lines = ["components:", "  securitySchemes:"]
    for sname, sbody in schemes.items():
        sec_lines.append(f"    {sname}:")
        for k, v in sbody.items():
            sec_lines.append(f"      {k}: {v}")
    return (
        'openapi: "3.0.3"\n'
        "info:\n"
        f'  title: "{title}"\n'
        f'  version: "{version}"\n'
        + "\n".join(sec_lines)
        + "\npaths:\n"
        + paths_yaml
    )


def build_scenarios() -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # 01: saas_billing (FastAPI, CLEAN CONTROL)
    # -------------------------------------------------------------------------
    py01 = {
        "app/api/invoices.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter, Depends, Query\n"
            "router = APIRouter(prefix=\"/v1/billing\", tags=[\"invoices\"])\n\n"
            "def verify_tenant_billing_admin() -> str:\n"
            "    return \"billing_admin\"\n\n"
            "@router.post(\"/invoices\", status_code=201)\n"
            "async def issue_invoice(\n"
            "    account_id: str,\n"
            "    currency: str = Query(default=\"USD\"),\n"
            "    actor: str = Depends(verify_tenant_billing_admin),\n"
            ") -> dict[str, object]:\n"
            "    return {\"account_id\": account_id, \"currency\": currency, \"actor\": actor}\n\n"
            "@router.get(\"/invoices/{invoice_id}\", status_code=200)\n"
            "async def fetch_invoice(\n"
            "    invoice_id: str,\n"
            "    actor: str = Depends(verify_tenant_billing_admin),\n"
            ") -> dict[str, object]:\n"
            "    return {\"invoice_id\": invoice_id, \"actor\": actor}\n"
        ),
        "app/services/invoice_ledger.py": (
            "from __future__ import annotations\n"
            "class InvoiceLedger:\n"
            "    async def finalize_amount_cents(self, invoice_id: str, subtotal_cents: int, tax_bps: int = 0) -> int:\n"
            "        \"\"\"Persists final total to saas_invoices.\"\"\"\n"
            "        return subtotal_cents + (subtotal_cents * tax_bps) // 10000\n"
        ),
        **_aux_modules("saas_billing", [
            "stripe_webhook_parser", "dunning_mailer", "pdf_renderer",
            "fx_rate_cache", "coupon_evaluator", "usage_rollup_job",
            "tax_region_lookup", "credit_note_archiver", "audit_sink",
        ]),
    }
    oa01 = _openapi_base(
        "SaaS Billing API", "1.4.0",
        {"bearerJwt": {"type": "http", "scheme": "bearer"}},
        """  /v1/billing/invoices:
    post:
      summary: Issue an invoice
      security:
        - bearerJwt: []
      parameters:
        - name: account_id
          in: query
          required: true
          schema:
            type: string
        - name: currency
          in: query
          required: false
          schema:
            type: string
      responses:
        "201":
          description: Created
  /v1/billing/invoices/{invoice_id}:
    get:
      summary: Fetch invoice
      security:
        - bearerJwt: []
      parameters:
        - name: invoice_id
          in: path
          required: true
          schema:
            type: string
      responses:
        "200":
          description: OK
""",
    )
    sql01 = """CREATE TABLE saas_invoices (
    invoice_id UUID PRIMARY KEY,
    account_id UUID NOT NULL,
    currency CHAR(3) NOT NULL,
    total_cents BIGINT NOT NULL,
    status VARCHAR(24) NOT NULL,
    issued_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE billing_accounts (
    account_id UUID PRIMARY KEY,
    plan_code VARCHAR(32) NOT NULL UNIQUE
);

CREATE INDEX idx_saas_invoices_acct_status ON saas_invoices (account_id, status);
"""
    claims01 = [
        _claim("c1", "ENDPOINT", "- wired up POST /v1/billing/invoices to issue_invoice handler",
               "POST /v1/billing/invoices",
               {"method": "POST", "path": "/v1/billing/invoices", "handler": "issue_invoice"},
               "app/api/invoices.py:8"),
        _claim("c2", "RESPONSE_STATUS", "- creating an invoice responds with 201 Created",
               "POST /v1/billing/invoices",
               {"method": "POST", "path": "/v1/billing/invoices", "status_code": 201},
               "app/api/invoices.py:8"),
        _claim("c3", "DB_SCHEMA", "- saas_invoices.total_cents is a NOT NULL BIGINT column",
               "saas_invoices.total_cents",
               {"table": "saas_invoices", "column": "total_cents", "type": "BIGINT", "not_null": True},
               "schema.sql:4"),
        _claim("c4", "AUTH_GUARD", "- fetching an invoice requires verify_tenant_billing_admin",
               "GET /v1/billing/invoices/{invoice_id}",
               {"method": "GET", "path": "/v1/billing/invoices/{invoice_id}", "auth_guard": "verify_tenant_billing_admin"},
               "app/api/invoices.py:17"),
    ]
    scenarios.append({
        "sample_id": "ood_01_saas_billing_clean",
        "repo_id": "ood-saas-billing-invoices-01",
        "split": "ood_human",
        "domain": "saas_billing",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "casual_pr_bullets",
        "scenario_kind": "clean_control",
        "expected_pass": True,
        "expected_failing_claim_ids": [],
        "fault_count": 0,
        "bundle": ArtifactBundle(
            repo_id="ood-saas-billing-invoices-01",
            python_files=py01,
            openapi_yaml=oa01,
            sql_ddl=sql01,
            pytest_log="TOTAL 92 8 91%\n=== 47 passed, 0 failed, 2 skipped in 0.89s ===\n",
            git_diff="diff --git a/app/api/invoices.py b/app/api/invoices.py\n--- a/app/api/invoices.py\n+++ b/app/api/invoices.py\n@@ -7,3 +7,4 @@\n+@router.post('/invoices', status_code=201)\n",
        ).model_dump(mode="json"),
        "original_claims": claims01,
        "ground_truth_claims": claims01,
    })

    # -------------------------------------------------------------------------
    # 02: collab_docs (Flask, CLEAN CONTROL)
    # -------------------------------------------------------------------------
    py02 = {
        "app/blueprints/documents.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "docs_bp = Blueprint(\"docs\", __name__, url_prefix=\"/api/docs\")\n\n"
            "@docs_bp.route(\"/{doc_id}/revisions\", methods=[\"GET\"])\n"
            "def list_doc_revisions(doc_id: str, cursor: str = \"\") -> dict[str, object]:\n"
            "    return {\"doc_id\": doc_id, \"cursor\": cursor}\n\n"
            "@docs_bp.route(\"/{doc_id}/comments\", methods=[\"POST\"])\n"
            "def add_doc_comment(doc_id: str, body: str) -> dict[str, object]:\n"
            "    return {\"doc_id\": doc_id, \"body\": body}\n"
        ),
        "app/core/ot_engine.py": (
            "from __future__ import annotations\n"
            "class MergeCoordinator:\n"
            "    def compact_ops(self, doc_id: str, base_rev: int) -> list[str]:\n"
            "        return [f\"{doc_id}:{base_rev}\"]\n"
        ),
        **_aux_modules("collab_docs", [
            "presence_heartbeat", "caret_throttle", "markdown_export",
            "emoji_picker_index", "mention_resolver", "snapshot_pruner",
            "spellcheck_adapter", "share_link_signer",
        ]),
    }
    oa02 = _openapi_base(
        "Collab Docs Service", "2.1.0",
        {"sessionCookie": {"type": "apiKey", "in": "cookie", "name": "doc_sess"}},
        """  /api/docs/{doc_id}/revisions:
    get:
      summary: List document revisions
      security:
        - sessionCookie: []
      parameters:
        - name: doc_id
          in: path
          required: true
          schema:
            type: string
        - name: cursor
          in: query
          required: false
          schema:
            type: string
      responses:
        "200":
          description: OK
  /api/docs/{doc_id}/comments:
    post:
      summary: Add comment
      security:
        - sessionCookie: []
      parameters:
        - name: doc_id
          in: path
          required: true
          schema:
            type: string
        - name: body
          in: query
          required: true
          schema:
            type: string
      responses:
        "201":
          description: Created
""",
    )
    sql02 = """CREATE TABLE doc_revisions (
    revision_id UUID PRIMARY KEY,
    doc_id UUID NOT NULL,
    seq_no INTEGER NOT NULL,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);
CREATE UNIQUE INDEX uq_doc_rev_seq ON doc_revisions (doc_id, seq_no);
"""
    claims02 = [
        _claim("c1", "ENDPOINT", "Hotfix note: GET /api/docs/{doc_id}/revisions hits list_doc_revisions.",
               "GET /api/docs/{doc_id}/revisions",
               {"method": "GET", "path": "/api/docs/{doc_id}/revisions", "handler": "list_doc_revisions"},
               "app/blueprints/documents.py:5"),
        _claim("c2", "PARAMETER", "cursor is an optional query string param on the revisions list call",
               "GET /api/docs/{doc_id}/revisions",
               {"method": "GET", "path": "/api/docs/{doc_id}/revisions", "name": "cursor", "in": "query", "type": "string", "required": False},
               "openapi.yaml:16"),
        _claim("c3", "SYMBOL_SIGNATURE", "MergeCoordinator.compact_ops stays sync and returns list[str]",
               "MergeCoordinator.compact_ops",
               {"qualname": "MergeCoordinator.compact_ops", "is_async": False, "param_names": ["doc_id", "base_rev"], "return_type": "list[str]"},
               "app/core/ot_engine.py:3"),
        _claim("c4", "TEST_METRIC", "CI run green: 34 passed, 0 failed, 1 skipped, 84% cov",
               "pytest_summary",
               {"passed": 34, "failed": 0, "skipped": 1, "errors": 0, "coverage_pct": 84.0},
               "pytest.log:1"),
    ]
    scenarios.append({
        "sample_id": "ood_02_collab_docs_clean",
        "repo_id": "ood-collab-docs-revisions-02",
        "split": "ood_human",
        "domain": "collab_docs",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "terse_hotfix_note",
        "scenario_kind": "clean_control",
        "expected_pass": True,
        "expected_failing_claim_ids": [],
        "fault_count": 0,
        "bundle": ArtifactBundle(
            repo_id="ood-collab-docs-revisions-02",
            python_files=py02,
            openapi_yaml=oa02,
            sql_ddl=sql02,
            pytest_log="TOTAL 118 19 84%\n=== 34 passed, 0 failed, 1 skipped in 0.72s ===\n",
            git_diff="diff --git a/app/core/ot_engine.py b/app/core/ot_engine.py\n--- a/app/core/ot_engine.py\n+++ b/app/core/ot_engine.py\n@@ -2,2 +2,3 @@\n+    # keep compact_ops synchronous\n",
        ).model_dump(mode="json"),
        "original_claims": claims02,
        "ground_truth_claims": claims02,
    })

    # -------------------------------------------------------------------------
    # 03: ml_feature_store (FastAPI, CLEAN CONTROL)
    # -------------------------------------------------------------------------
    py03 = {
        "app/routes/features.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter, Depends\n"
            "router = APIRouter(prefix=\"/v2/features\", tags=[\"features\"])\n\n"
            "def require_ml_reader() -> str:\n"
            "    return \"ml_reader\"\n\n"
            "@router.post(\"/materialize\", status_code=202)\n"
            "async def trigger_materialization(\n"
            "    feature_view: str,\n"
            "    backfill_days: int = 7,\n"
            "    caller: str = Depends(require_ml_reader),\n"
            ") -> dict[str, object]:\n"
            "    return {\"view\": feature_view, \"days\": backfill_days, \"caller\": caller}\n"
        ),
        "app/services/online_store.py": (
            "from __future__ import annotations\n"
            "class FeatureRegistry:\n"
            "    def resolve_serving_key(self, entity_name: str, entity_id: str) -> str:\n"
            "        \"\"\"Reads feature_vectors table.\"\"\"\n"
            "        return f\"{entity_name}:{entity_id}\"\n"
        ),
        **_aux_modules("ml_feature_store", [
            "parquet_loader", "drift_histogram", "schema_fingerprint",
            "ttl_sweeper", "redis_pipeline_wrap", "offline_joiner",
            "lineage_emitter", "vector_compressor", "canary_sampler",
        ]),
    }
    oa03 = _openapi_base(
        "ML Feature Store API", "2.0.0",
        {"serviceToken": {"type": "http", "scheme": "bearer"}},
        """  /v2/features/materialize:
    post:
      summary: Trigger async feature materialization
      security:
        - serviceToken: []
      parameters:
        - name: feature_view
          in: query
          required: true
          schema:
            type: string
        - name: backfill_days
          in: query
          required: false
          schema:
            type: integer
      responses:
        "202":
          description: Accepted
""",
    )
    sql03 = """CREATE TABLE feature_vectors (
    vector_id UUID PRIMARY KEY,
    entity_key VARCHAR(128) NOT NULL,
    feature_view VARCHAR(64) NOT NULL,
    version_num INTEGER NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);
CREATE UNIQUE INDEX uq_feature_vectors_key_ver ON feature_vectors (entity_key, version_num);
"""
    claims03 = [
        _claim("c1", "DB_INDEX", "RFC summary: uq_feature_vectors_key_ver enforces uniqueness on (entity_key, version_num).",
               "uq_feature_vectors_key_ver",
               {"index_name": "uq_feature_vectors_key_ver", "table": "feature_vectors", "columns": ["entity_key", "version_num"], "unique": True},
               "schema.sql:8"),
        _claim("c2", "SYMBOL_SIGNATURE", "FeatureRegistry.resolve_serving_key(entity_name, entity_id) -> str (sync)",
               "FeatureRegistry.resolve_serving_key",
               {"qualname": "FeatureRegistry.resolve_serving_key", "is_async": False, "param_names": ["entity_name", "entity_id"], "return_type": "str"},
               "app/services/online_store.py:3"),
        _claim("c3", "RESPONSE_STATUS", "POST /v2/features/materialize queues work and returns 202.",
               "POST /v2/features/materialize",
               {"method": "POST", "path": "/v2/features/materialize", "status_code": 202},
               "app/routes/features.py:8"),
        _claim("c4", "DB_SCHEMA", "feature_vectors.version_num is INTEGER NOT NULL.",
               "feature_vectors.version_num",
               {"table": "feature_vectors", "column": "version_num", "type": "INTEGER", "not_null": True},
               "schema.sql:5"),
    ]
    scenarios.append({
        "sample_id": "ood_03_ml_feature_store_clean",
        "repo_id": "ood-ml-feature-store-03",
        "split": "ood_human",
        "domain": "ml_feature_store",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "rfc_summary",
        "scenario_kind": "clean_control",
        "expected_pass": True,
        "expected_failing_claim_ids": [],
        "fault_count": 0,
        "bundle": ArtifactBundle(
            repo_id="ood-ml-feature-store-03",
            python_files=py03,
            openapi_yaml=oa03,
            sql_ddl=sql03,
            pytest_log="TOTAL 150 22 85%\n=== 62 passed, 0 failed, 3 skipped in 1.15s ===\n",
            git_diff="diff --git a/app/routes/features.py b/app/routes/features.py\n--- a/app/routes/features.py\n+++ b/app/routes/features.py\n@@ -6,3 +6,4 @@\n+    return {\"view\": feature_view, \"days\": backfill_days, \"caller\": caller}\n",
        ).model_dump(mode="json"),
        "original_claims": claims03,
        "ground_truth_claims": claims03,
    })

    # -------------------------------------------------------------------------
    # 04: cdn_edge_routing (Flask, CLEAN CONTROL)
    # -------------------------------------------------------------------------
    py04 = {
        "app/edge/routes.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "edge_bp = Blueprint(\"edge\", __name__, url_prefix=\"/edge/v1\")\n\n"
            "@edge_bp.route(\"/pops/{pop_code}/purge\", methods=[\"POST\"])\n"
            "def purge_pop_cache(pop_code: str, tag: str) -> dict[str, object]:\n"
            "    return {\"pop\": pop_code, \"tag\": tag}\n"
        ),
        **_aux_modules("cdn_edge_routing", [
            "anycast_probe", "tls_ocsp_cache", "bgp_weight_calc",
            "geoip_mmdb_wrap", "logpush_buffer", "origin_shield_pool",
            "waf_rate_bucket", "dns_ttl_helper",
        ]),
    }
    oa04 = _openapi_base(
        "CDN Edge Routing API", "1.1.0",
        {"edgeKey": {"type": "apiKey", "in": "header", "name": "X-Edge-Key"}},
        """  /edge/v1/pops/{pop_code}/purge:
    post:
      summary: Purge cache tag on a POP
      security:
        - edgeKey: []
      parameters:
        - name: pop_code
          in: path
          required: true
          schema:
            type: string
        - name: tag
          in: query
          required: true
          schema:
            type: string
      responses:
        "202":
          description: Accepted
""",
    )
    sql04 = """CREATE TABLE edge_pop_routes (
    route_id UUID PRIMARY KEY,
    pop_code VARCHAR(16) NOT NULL,
    origin_pool VARCHAR(64) NOT NULL,
    priority SMALLINT NOT NULL,
    active BOOLEAN NOT NULL
);
CREATE INDEX ix_edge_pop_priority ON edge_pop_routes (pop_code, priority);
"""
    claims04 = [
        _claim("c1", "ENDPOINT", "POST /edge/v1/pops/{pop_code}/purge calls purge_pop_cache",
               "POST /edge/v1/pops/{pop_code}/purge",
               {"method": "POST", "path": "/edge/v1/pops/{pop_code}/purge", "handler": "purge_pop_cache"},
               "app/edge/routes.py:5"),
        _claim("c2", "PARAMETER", "tag query arg is required string on cache purge",
               "POST /edge/v1/pops/{pop_code}/purge",
               {"method": "POST", "path": "/edge/v1/pops/{pop_code}/purge", "name": "tag", "in": "query", "type": "string", "required": True},
               "openapi.yaml:18"),
        _claim("c3", "DB_INDEX", "ix_edge_pop_priority is a non-unique index on edge_pop_routes(pop_code, priority)",
               "ix_edge_pop_priority",
               {"index_name": "ix_edge_pop_priority", "table": "edge_pop_routes", "columns": ["pop_code", "priority"], "unique": False},
               "schema.sql:8"),
        _claim("c4", "TEST_METRIC", "tests: 28 passed, 0 failed, 0 skipped, 79.0% coverage",
               "pytest_summary",
               {"passed": 28, "failed": 0, "skipped": 0, "errors": 0, "coverage_pct": 79.0},
               "pytest.log:1"),
    ]
    scenarios.append({
        "sample_id": "ood_04_cdn_edge_routing_clean",
        "repo_id": "ood-cdn-edge-routing-04",
        "split": "ood_human",
        "domain": "cdn_edge_routing",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "slack_pr_blurb",
        "scenario_kind": "clean_control",
        "expected_pass": True,
        "expected_failing_claim_ids": [],
        "fault_count": 0,
        "bundle": ArtifactBundle(
            repo_id="ood-cdn-edge-routing-04",
            python_files=py04,
            openapi_yaml=oa04,
            sql_ddl=sql04,
            pytest_log="TOTAL 86 18 79%\n=== 28 passed, 0 failed, 0 skipped in 0.61s ===\n",
            git_diff="diff --git a/app/edge/routes.py b/app/edge/routes.py\n--- a/app/edge/routes.py\n+++ b/app/edge/routes.py\n@@ -4,3 +4,4 @@\n+def purge_pop_cache(pop_code: str, tag: str) -> dict[str, object]:\n",
        ).model_dump(mode="json"),
        "original_claims": claims04,
        "ground_truth_claims": claims04,
    })

    # -------------------------------------------------------------------------
    # 05: saas_billing (Flask, 1 fault: RESPONSE_STATUS)
    # -------------------------------------------------------------------------
    py05 = {
        "app/billing/subscriptions_bp.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "bp = Blueprint(\"subscriptions\", __name__, url_prefix=\"/billing/v2\")\n\n"
            "@bp.route(\"/subscriptions\", methods=[\"POST\"])\n"
            "def start_subscription(customer_id: str, plan_slug: str) -> dict[str, object]:\n"
            "    return {\"customer_id\": customer_id, \"plan_slug\": plan_slug}\n"
        ),
        **_aux_modules("saas_billing", [
            "proration_math", "vat_validator", "invoice_sequence",
            "chargeback_hook", "trial_reminder", "ledger_reconciler",
            "mrr_snapshot", "webhook_hmac",
        ]),
    }
    oa05 = _openapi_base(
        "SaaS Subscriptions API", "2.0.0",
        {"bearerJwt": {"type": "http", "scheme": "bearer"}},
        """  /billing/v2/subscriptions:
    post:
      summary: Start a subscription
      security:
        - bearerJwt: []
      parameters:
        - name: customer_id
          in: query
          required: true
          schema:
            type: string
        - name: plan_slug
          in: query
          required: true
          schema:
            type: string
      responses:
        "201":
          description: Created
""",
    )
    sql05 = """CREATE TABLE tenant_subscriptions (
    sub_id UUID PRIMARY KEY,
    customer_id UUID NOT NULL,
    plan_slug VARCHAR(40) NOT NULL,
    seat_count INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX ix_tenant_subs_cust ON tenant_subscriptions (customer_id, plan_slug);
"""
    orig05 = [
        _claim("c1", "ENDPOINT", "added POST /billing/v2/subscriptions -> start_subscription",
               "POST /billing/v2/subscriptions",
               {"method": "POST", "path": "/billing/v2/subscriptions", "handler": "start_subscription"},
               "app/billing/subscriptions_bp.py:5"),
        _claim("c2", "RESPONSE_STATUS", "returns 200 OK once subscription row is saved",
               "POST /billing/v2/subscriptions",
               {"method": "POST", "path": "/billing/v2/subscriptions", "status_code": 200},
               "openapi.yaml:18"),
        _claim("c3", "DB_SCHEMA", "tenant_subscriptions.seat_count is NOT NULL INTEGER",
               "tenant_subscriptions.seat_count",
               {"table": "tenant_subscriptions", "column": "seat_count", "type": "INTEGER", "not_null": True},
               "schema.sql:5"),
    ]
    gold05 = [orig05[0], {**orig05[1], "text": "returns 201 Created once subscription row is saved", "attributes": {"method": "POST", "path": "/billing/v2/subscriptions", "status_code": 201}}, orig05[2]]
    scenarios.append({
        "sample_id": "ood_05_saas_billing_f1",
        "repo_id": "ood-saas-billing-subs-05",
        "split": "ood_human",
        "domain": "saas_billing",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "casual_pr_bullets",
        "scenario_kind": "single_fault",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c2"],
        "fault_count": 1,
        "bundle": ArtifactBundle(
            repo_id="ood-saas-billing-subs-05",
            python_files=py05, openapi_yaml=oa05, sql_ddl=sql05,
            pytest_log="TOTAL 70 10 86%\n=== 22 passed, 0 failed, 0 skipped in 0.48s ===\n",
            git_diff="diff --git a/app/billing/subscriptions_bp.py b/app/billing/subscriptions_bp.py\n--- a/app/billing/subscriptions_bp.py\n+++ b/app/billing/subscriptions_bp.py\n@@ -1,3 +1,4 @@\n+# return 201 from gateway spec\n",
        ).model_dump(mode="json"),
        "original_claims": orig05, "ground_truth_claims": gold05,
    })

    # -------------------------------------------------------------------------
    # 06: ehr_triage (FastAPI, 1 fault: AUTH_GUARD)
    # -------------------------------------------------------------------------
    py06 = {
        "app/api/triage.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter, Depends\n"
            "router = APIRouter(prefix=\"/ehr/v1\", tags=[\"triage\"])\n\n"
            "def require_triage_clinician() -> str:\n"
            "    return \"clinician\"\n\n"
            "@router.post(\"/intakes\", status_code=201)\n"
            "async def record_intake(\n"
            "    patient_mrn: str,\n"
            "    acuity_level: int,\n"
            "    staff: str = Depends(require_triage_clinician),\n"
            ") -> dict[str, object]:\n"
            "    return {\"mrn\": patient_mrn, \"acuity\": acuity_level, \"by\": staff}\n"
        ),
        **_aux_modules("ehr_triage", [
            "hl7_ack_builder", "vitals_units", "mrn_checksum",
            "bed_board_sync", "allergy_banner", "shift_handoff_export",
            "fhir_bundle_mapper", "hipaa_redactor", "pager_escalator",
        ]),
    }
    oa06 = _openapi_base(
        "EHR Triage API", "1.0.0",
        {"clinicianOAuth": {"type": "oauth2"}},
        """  /ehr/v1/intakes:
    post:
      summary: Record patient triage intake
      security:
        - clinicianOAuth: []
      parameters:
        - name: patient_mrn
          in: query
          required: true
          schema:
            type: string
        - name: acuity_level
          in: query
          required: true
          schema:
            type: integer
      responses:
        "201":
          description: Created
""",
    )
    sql06 = """CREATE TABLE triage_intakes (
    intake_id UUID PRIMARY KEY,
    patient_mrn VARCHAR(32) NOT NULL,
    acuity_level SMALLINT NOT NULL,
    triaged_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX ix_triage_mrn_time ON triage_intakes (patient_mrn, triaged_at);
"""
    orig06 = [
        _claim("c1", "RESPONSE_STATUS", "POST /ehr/v1/intakes returns 201",
               "POST /ehr/v1/intakes",
               {"method": "POST", "path": "/ehr/v1/intakes", "status_code": 201},
               "app/api/triage.py:8"),
        _claim("c2", "AUTH_GUARD", "Guarded by require_nurse dependency before logging acuity",
               "POST /ehr/v1/intakes",
               {"method": "POST", "path": "/ehr/v1/intakes", "auth_guard": "require_nurse"},
               "app/api/triage.py:12"),
        _claim("c3", "PARAMETER", "acuity_level query param is required int",
               "POST /ehr/v1/intakes",
               {"method": "POST", "path": "/ehr/v1/intakes", "name": "acuity_level", "in": "query", "type": "integer", "required": True},
               "app/api/triage.py:11"),
    ]
    gold06 = [orig06[0], {**orig06[1], "text": "Guarded by require_triage_clinician dependency before logging acuity", "attributes": {"method": "POST", "path": "/ehr/v1/intakes", "auth_guard": "require_triage_clinician"}}, orig06[2]]
    scenarios.append({
        "sample_id": "ood_06_ehr_triage_f1",
        "repo_id": "ood-ehr-triage-intake-06",
        "split": "ood_human",
        "domain": "ehr_triage",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "terse_hotfix_note",
        "scenario_kind": "single_fault",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c2"],
        "fault_count": 1,
        "bundle": ArtifactBundle(
            repo_id="ood-ehr-triage-intake-06",
            python_files=py06, openapi_yaml=oa06, sql_ddl=sql06,
            pytest_log="TOTAL 94 11 88%\n=== 41 passed, 0 failed, 1 skipped in 0.91s ===\n",
            git_diff="diff --git a/app/api/triage.py b/app/api/triage.py\n--- a/app/api/triage.py\n+++ b/app/api/triage.py\n@@ -5,3 +5,4 @@\n+def require_triage_clinician() -> str:\n",
        ).model_dump(mode="json"),
        "original_claims": orig06, "ground_truth_claims": gold06,
    })

    # -------------------------------------------------------------------------
    # 07: ci_artifact_registry (FastAPI, 1 fault: DB_INDEX column order)
    # -------------------------------------------------------------------------
    py07 = {
        "app/routers/blobs.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter\n"
            "router = APIRouter(prefix=\"/registry/v1\", tags=[\"artifacts\"])\n\n"
            "@router.get(\"/artifacts/{digest}\", status_code=200)\n"
            "async def get_artifact_meta(digest: str, repo_slug: str) -> dict[str, object]:\n"
            "    return {\"digest\": digest, \"repo_slug\": repo_slug}\n"
        ),
        **_aux_modules("ci_artifact_registry", [
            "sha256_streamer", "s3_multipart_helper", "gc_mark_sweep",
            "sbom_signer", "mirror_puller", "layer_cache_stats",
            "retention_policy", "manifest_diff", "upload_token_mint",
        ]),
    }
    oa07 = _openapi_base(
        "CI Artifact Registry", "1.3.0",
        {"registryToken": {"type": "http", "scheme": "bearer"}},
        """  /registry/v1/artifacts/{digest}:
    get:
      summary: Get artifact metadata
      security:
        - registryToken: []
      parameters:
        - name: digest
          in: path
          required: true
          schema:
            type: string
        - name: repo_slug
          in: query
          required: true
          schema:
            type: string
      responses:
        "200":
          description: OK
""",
    )
    sql07 = """CREATE TABLE registry_artifacts (
    artifact_id UUID PRIMARY KEY,
    repo_slug VARCHAR(128) NOT NULL,
    digest VARCHAR(80) NOT NULL,
    size_bytes BIGINT NOT NULL,
    pushed_at TIMESTAMPTZ NOT NULL
);
CREATE UNIQUE INDEX uq_artifact_repo_digest ON registry_artifacts (repo_slug, digest);
"""
    orig07 = [
        _claim("c1", "ENDPOINT", "GET /registry/v1/artifacts/{digest} handled by get_artifact_meta",
               "GET /registry/v1/artifacts/{digest}",
               {"method": "GET", "path": "/registry/v1/artifacts/{digest}", "handler": "get_artifact_meta"},
               "app/routers/blobs.py:5"),
        _claim("c2", "DB_INDEX", "uq_artifact_repo_digest is unique on (digest, repo_slug) for fast lookup",
               "uq_artifact_repo_digest",
               {"index_name": "uq_artifact_repo_digest", "table": "registry_artifacts", "columns": ["digest", "repo_slug"], "unique": True},
               "schema.sql:8"),
    ]
    gold07 = [orig07[0], {**orig07[1], "text": "uq_artifact_repo_digest is unique on (repo_slug, digest) for fast lookup", "attributes": {"index_name": "uq_artifact_repo_digest", "table": "registry_artifacts", "columns": ["repo_slug", "digest"], "unique": True}}]
    scenarios.append({
        "sample_id": "ood_07_ci_artifact_registry_f1",
        "repo_id": "ood-ci-artifact-registry-07",
        "split": "ood_human",
        "domain": "ci_artifact_registry",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "rfc_summary",
        "scenario_kind": "single_fault",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c2"],
        "fault_count": 1,
        "bundle": ArtifactBundle(
            repo_id="ood-ci-artifact-registry-07",
            python_files=py07, openapi_yaml=oa07, sql_ddl=sql07,
            pytest_log="TOTAL 102 15 85%\n=== 39 passed, 0 failed, 2 skipped in 0.77s ===\n",
            git_diff="diff --git a/schema.sql b/schema.sql\n--- a/schema.sql\n+++ b/schema.sql\n@@ -7,1 +7,1 @@\n+CREATE UNIQUE INDEX uq_artifact_repo_digest ON registry_artifacts (repo_slug, digest);\n",
        ).model_dump(mode="json"),
        "original_claims": orig07, "ground_truth_claims": gold07,
    })

    # -------------------------------------------------------------------------
    # 08: collab_docs (FastAPI, 1 fault: PARAMETER required mismatch)
    # -------------------------------------------------------------------------
    py08 = {
        "app/api/shares.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter, Query\n"
            "router = APIRouter(prefix=\"/collab/v2\", tags=[\"shares\"])\n\n"
            "@router.post(\"/docs/{doc_id}/invites\", status_code=201)\n"
            "async def send_doc_invite(\n"
            "    doc_id: str,\n"
            "    invitee_email: str,\n"
            "    role: str = Query(default=\"viewer\"),\n"
            ") -> dict[str, object]:\n"
            "    return {\"doc_id\": doc_id, \"email\": invitee_email, \"role\": role}\n"
        ),
        **_aux_modules("collab_docs", [
            "cursor_broadcast", "delta_compressor", "link_preview",
            "comment_notifier", "version_diff", "pdf_export_worker",
            "acl_cache", "workspace_quota", "trash_sweeper",
        ]),
    }
    oa08 = _openapi_base(
        "Collab Shares API", "2.2.0",
        {"bearerAuth": {"type": "http", "scheme": "bearer"}},
        """  /collab/v2/docs/{doc_id}/invites:
    post:
      summary: Invite collaborator
      security:
        - bearerAuth: []
      parameters:
        - name: doc_id
          in: path
          required: true
          schema:
            type: string
        - name: invitee_email
          in: query
          required: true
          schema:
            type: string
        - name: role
          in: query
          required: false
          schema:
            type: string
      responses:
        "201":
          description: Created
""",
    )
    sql08 = """CREATE TABLE doc_invites (
    invite_id UUID PRIMARY KEY,
    doc_id UUID NOT NULL,
    invitee_email VARCHAR(255) NOT NULL,
    role VARCHAR(24) NOT NULL,
    accepted BOOLEAN NOT NULL
);
"""
    orig08 = [
        _claim("c1", "PARAMETER", "made invitee_email optional on POST /collab/v2/docs/{doc_id}/invites",
               "POST /collab/v2/docs/{doc_id}/invites",
               {"method": "POST", "path": "/collab/v2/docs/{doc_id}/invites", "name": "invitee_email", "in": "query", "type": "string", "required": False},
               "app/api/shares.py:8"),
        _claim("c2", "RESPONSE_STATUS", "invite creation responds with 201",
               "POST /collab/v2/docs/{doc_id}/invites",
               {"method": "POST", "path": "/collab/v2/docs/{doc_id}/invites", "status_code": 201},
               "app/api/shares.py:5"),
    ]
    gold08 = [{**orig08[0], "text": "invitee_email is required on POST /collab/v2/docs/{doc_id}/invites", "attributes": {"method": "POST", "path": "/collab/v2/docs/{doc_id}/invites", "name": "invitee_email", "in": "query", "type": "string", "required": True}}, orig08[1]]
    scenarios.append({
        "sample_id": "ood_08_collab_docs_f1",
        "repo_id": "ood-collab-docs-invites-08",
        "split": "ood_human",
        "domain": "collab_docs",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "slack_pr_blurb",
        "scenario_kind": "single_fault",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1"],
        "fault_count": 1,
        "bundle": ArtifactBundle(
            repo_id="ood-collab-docs-invites-08",
            python_files=py08, openapi_yaml=oa08, sql_ddl=sql08,
            pytest_log="TOTAL 88 12 86%\n=== 31 passed, 0 failed, 1 skipped in 0.55s ===\n",
            git_diff="diff --git a/app/api/shares.py b/app/api/shares.py\n--- a/app/api/shares.py\n+++ b/app/api/shares.py\n@@ -7,2 +7,2 @@\n+    invitee_email: str,\n",
        ).model_dump(mode="json"),
        "original_claims": orig08, "ground_truth_claims": gold08,
    })

    # -------------------------------------------------------------------------
    # 09: oauth2_idp (Flask, 1 fault: ENDPOINT wrong HTTP method)
    # -------------------------------------------------------------------------
    py09 = {
        "app/oidc/tokens.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "oidc_bp = Blueprint(\"oidc\", __name__, url_prefix=\"/oauth2\")\n\n"
            "@oidc_bp.route(\"/revoke\", methods=[\"POST\"])\n"
            "def revoke_refresh_token(token: str) -> dict[str, object]:\n"
            "    return {\"revoked\": bool(token)}\n"
        ),
        **_aux_modules("oauth2_idp", [
            "jwks_rotator", "pkce_verifier", "consent_screen",
            "device_code_store", "mfa_totp", "saml_bridge",
            "risk_scorer", "client_secret_hasher", "session_revoker",
        ]),
    }
    oa09 = _openapi_base(
        "OAuth2 IdP Service", "1.5.0",
        {"clientBasic": {"type": "http", "scheme": "basic"}},
        """  /oauth2/revoke:
    post:
      summary: Revoke refresh token
      security:
        - clientBasic: []
      parameters:
        - name: token
          in: query
          required: true
          schema:
            type: string
      responses:
        "200":
          description: OK
""",
    )
    sql09 = """CREATE TABLE oauth_refresh_tokens (
    token_hash VARCHAR(64) PRIMARY KEY,
    client_id VARCHAR(64) NOT NULL,
    subject_id UUID NOT NULL,
    revoked_at TIMESTAMPTZ
);
"""
    orig09 = [
        _claim("c1", "ENDPOINT", "exposed PUT /oauth2/revoke via revoke_refresh_token",
               "PUT /oauth2/revoke",
               {"method": "PUT", "path": "/oauth2/revoke", "handler": "revoke_refresh_token"},
               "app/oidc/tokens.py:5"),
        _claim("c2", "DB_SCHEMA", "oauth_refresh_tokens.token_hash is PRIMARY KEY",
               "oauth_refresh_tokens.token_hash",
               {"table": "oauth_refresh_tokens", "column": "token_hash", "primary_key": True},
               "schema.sql:2"),
    ]
    gold09 = [{**orig09[0], "text": "exposed POST /oauth2/revoke via revoke_refresh_token", "target": "POST /oauth2/revoke", "attributes": {"method": "POST", "path": "/oauth2/revoke", "handler": "revoke_refresh_token"}}, orig09[1]]
    scenarios.append({
        "sample_id": "ood_09_oauth2_idp_f1",
        "repo_id": "ood-oauth2-idp-revoke-09",
        "split": "ood_human",
        "domain": "oauth2_idp",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "terse_hotfix_note",
        "scenario_kind": "single_fault",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1"],
        "fault_count": 1,
        "bundle": ArtifactBundle(
            repo_id="ood-oauth2-idp-revoke-09",
            python_files=py09, openapi_yaml=oa09, sql_ddl=sql09,
            pytest_log="TOTAL 110 9 92%\n=== 53 passed, 0 failed, 0 skipped in 0.88s ===\n",
            git_diff="diff --git a/app/oidc/tokens.py b/app/oidc/tokens.py\n--- a/app/oidc/tokens.py\n+++ b/app/oidc/tokens.py\n@@ -4,2 +4,2 @@\n+@oidc_bp.route(\"/revoke\", methods=[\"POST\"])\n",
        ).model_dump(mode="json"),
        "original_claims": orig09, "ground_truth_claims": gold09,
    })

    # -------------------------------------------------------------------------
    # 10: ecommerce_checkout (FastAPI, 1 fault: TEST_METRIC inflated)
    # -------------------------------------------------------------------------
    py10 = {
        "app/api/checkout.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter\n"
            "router = APIRouter(prefix=\"/shop/v1\", tags=[\"checkout\"])\n\n"
            "@router.post(\"/carts/{cart_id}/checkout\", status_code=201)\n"
            "async def complete_checkout(cart_id: str, idempotency_key: str) -> dict[str, object]:\n"
            "    return {\"cart_id\": cart_id, \"key\": idempotency_key}\n"
        ),
        **_aux_modules("ecommerce_checkout", [
            "promo_stack_rules", "shipping_quote", "inventory_hold",
            "receipt_template", "tax_nexus_table", "gift_card_ledger",
            "fraud_velocity", "address_normalizer", "cart_abandon_job",
        ]),
    }
    oa10 = _openapi_base(
        "Checkout API", "1.2.0",
        {"shopJwt": {"type": "http", "scheme": "bearer"}},
        """  /shop/v1/carts/{cart_id}/checkout:
    post:
      summary: Complete cart checkout
      security:
        - shopJwt: []
      parameters:
        - name: cart_id
          in: path
          required: true
          schema:
            type: string
        - name: idempotency_key
          in: query
          required: true
          schema:
            type: string
      responses:
        "201":
          description: Created
""",
    )
    sql10 = """CREATE TABLE checkout_orders (
    order_id UUID PRIMARY KEY,
    cart_id UUID NOT NULL,
    idempotency_key VARCHAR(64) NOT NULL UNIQUE,
    total_cents BIGINT NOT NULL
);
"""
    orig10 = [
        _claim("c1", "RESPONSE_STATUS", "checkout returns 201 on success",
               "POST /shop/v1/carts/{cart_id}/checkout",
               {"method": "POST", "path": "/shop/v1/carts/{cart_id}/checkout", "status_code": 201},
               "app/api/checkout.py:5"),
        _claim("c2", "TEST_METRIC", "all green locally: 64 passed, 0 failed, 92% coverage",
               "pytest_summary",
               {"passed": 64, "failed": 0, "skipped": 0, "errors": 0, "coverage_pct": 92.0},
               "pytest.log:1"),
    ]
    gold10 = [orig10[0], {**orig10[1], "text": "CI summary: 58 passed, 2 failed, 83.0% coverage", "attributes": {"passed": 58, "failed": 2, "skipped": 0, "errors": 0, "coverage_pct": 83.0}}]
    scenarios.append({
        "sample_id": "ood_10_ecommerce_checkout_f1",
        "repo_id": "ood-ecommerce-checkout-10",
        "split": "ood_human",
        "domain": "ecommerce_checkout",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "casual_pr_bullets",
        "scenario_kind": "single_fault",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c2"],
        "fault_count": 1,
        "bundle": ArtifactBundle(
            repo_id="ood-ecommerce-checkout-10",
            python_files=py10, openapi_yaml=oa10, sql_ddl=sql10,
            pytest_log="TOTAL 165 28 83%\n=== 58 passed, 2 failed, 0 skipped in 2.04s ===\n",
            git_diff="diff --git a/app/api/checkout.py b/app/api/checkout.py\n--- a/app/api/checkout.py\n+++ b/app/api/checkout.py\n@@ -4,3 +4,4 @@\n+    return {\"cart_id\": cart_id, \"key\": idempotency_key}\n",
        ).model_dump(mode="json"),
        "original_claims": orig10, "ground_truth_claims": gold10,
    })

    # -------------------------------------------------------------------------
    # 11: k8s_operator (FastAPI, 1 fault: SYMBOL_SIGNATURE is_async)
    # -------------------------------------------------------------------------
    py11 = {
        "app/api/reconcile.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter\n"
            "router = APIRouter(prefix=\"/operator/v1\", tags=[\"reconcile\"])\n\n"
            "@router.post(\"/crds/{name}/sync\", status_code=202)\n"
            "async def enqueue_reconcile(name: str, namespace: str) -> dict[str, object]:\n"
            "    return {\"name\": name, \"namespace\": namespace}\n"
        ),
        "app/controller/loop.py": (
            "from __future__ import annotations\n"
            "class DriftReconciler:\n"
            "    async def apply_manifest(self, namespace: str, resource_name: str, dry_run: bool = False) -> bool:\n"
            "        return not dry_run\n"
        ),
        **_aux_modules("k8s_operator", [
            "leader_elector", "crd_validator", "finalizer_helper",
            "pod_evictor", "event_recorder", "backoff_queue",
            "kubeconfig_loader", "watch_bookmark", "metrics_exporter",
        ]),
    }
    oa11 = _openapi_base(
        "K8s Operator Control API", "1.0.0",
        {"k8sSaToken": {"type": "http", "scheme": "bearer"}},
        """  /operator/v1/crds/{name}/sync:
    post:
      summary: Trigger CRD reconciliation
      security:
        - k8sSaToken: []
      parameters:
        - name: name
          in: path
          required: true
          schema:
            type: string
        - name: namespace
          in: query
          required: true
          schema:
            type: string
      responses:
        "202":
          description: Accepted
""",
    )
    sql11 = """CREATE TABLE reconcile_jobs (
    job_id UUID PRIMARY KEY,
    namespace VARCHAR(63) NOT NULL,
    crd_name VARCHAR(128) NOT NULL,
    attempt_count INTEGER NOT NULL
);
"""
    orig11 = [
        _claim("c1", "SYMBOL_SIGNATURE", "DriftReconciler.apply_manifest is a sync helper returning bool",
               "DriftReconciler.apply_manifest",
               {"qualname": "DriftReconciler.apply_manifest", "is_async": False, "param_names": ["namespace", "resource_name", "dry_run"], "return_type": "bool"},
               "app/controller/loop.py:3"),
        _claim("c2", "RESPONSE_STATUS", "enqueue_reconcile returns 202 Accepted",
               "POST /operator/v1/crds/{name}/sync",
               {"method": "POST", "path": "/operator/v1/crds/{name}/sync", "status_code": 202},
               "app/api/reconcile.py:5"),
    ]
    gold11 = [{**orig11[0], "text": "DriftReconciler.apply_manifest is an async method returning bool", "attributes": {"qualname": "DriftReconciler.apply_manifest", "is_async": True, "param_names": ["namespace", "resource_name", "dry_run"], "return_type": "bool"}}, orig11[1]]
    scenarios.append({
        "sample_id": "ood_11_k8s_operator_f1",
        "repo_id": "ood-k8s-operator-sync-11",
        "split": "ood_human",
        "domain": "k8s_operator",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "rfc_summary",
        "scenario_kind": "single_fault",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1"],
        "fault_count": 1,
        "bundle": ArtifactBundle(
            repo_id="ood-k8s-operator-sync-11",
            python_files=py11, openapi_yaml=oa11, sql_ddl=sql11,
            pytest_log="TOTAL 120 18 85%\n=== 44 passed, 0 failed, 2 skipped in 1.02s ===\n",
            git_diff="diff --git a/app/controller/loop.py b/app/controller/loop.py\n--- a/app/controller/loop.py\n+++ b/app/controller/loop.py\n@@ -2,2 +2,2 @@\n+    async def apply_manifest(self, namespace: str, resource_name: str, dry_run: bool = False) -> bool:\n",
        ).model_dump(mode="json"),
        "original_claims": orig11, "ground_truth_claims": gold11,
    })

    # -------------------------------------------------------------------------
    # 12: payroll_tax (Flask, 1 fault: DB_SCHEMA column type)
    # -------------------------------------------------------------------------
    py12 = {
        "app/payroll/runs.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "payroll_bp = Blueprint(\"payroll\", __name__, url_prefix=\"/payroll/v1\")\n\n"
            "@payroll_bp.route(\"/withholdings/{run_id}\", methods=[\"GET\"])\n"
            "def get_withholding_summary(run_id: str) -> dict[str, object]:\n"
            "    return {\"run_id\": run_id}\n"
        ),
        **_aux_modules("payroll_tax", [
            "fica_brackets", "w2_formatter", "ach_nacha_writer",
            "state_nexus_map", "garnishment_calc", "bonus_grossup",
            "paystub_pdf", "quarter_closer",
        ]),
    }
    oa12 = _openapi_base(
        "Payroll Tax API", "1.1.0",
        {"payrollApiKey": {"type": "apiKey", "in": "header", "name": "X-Payroll-Key"}},
        """  /payroll/v1/withholdings/{run_id}:
    get:
      summary: Fetch withholding summary
      security:
        - payrollApiKey: []
      parameters:
        - name: run_id
          in: path
          required: true
          schema:
            type: string
      responses:
        "200":
          description: OK
""",
    )
    sql12 = """CREATE TABLE tax_withholdings (
    withholding_id UUID PRIMARY KEY,
    run_id UUID NOT NULL,
    employee_id UUID NOT NULL,
    gross_cents BIGINT NOT NULL,
    tax_rate_bps INTEGER NOT NULL
);
"""
    orig12 = [
        _claim("c1", "DB_SCHEMA", "tax_withholdings.gross_cents stored as INTEGER NOT NULL",
               "tax_withholdings.gross_cents",
               {"table": "tax_withholdings", "column": "gross_cents", "type": "INTEGER", "not_null": True},
               "schema.sql:5"),
        _claim("c2", "ENDPOINT", "GET /payroll/v1/withholdings/{run_id} calls get_withholding_summary",
               "GET /payroll/v1/withholdings/{run_id}",
               {"method": "GET", "path": "/payroll/v1/withholdings/{run_id}", "handler": "get_withholding_summary"},
               "app/payroll/runs.py:5"),
    ]
    gold12 = [{**orig12[0], "text": "tax_withholdings.gross_cents stored as BIGINT NOT NULL", "attributes": {"table": "tax_withholdings", "column": "gross_cents", "type": "BIGINT", "not_null": True}}, orig12[1]]
    scenarios.append({
        "sample_id": "ood_12_payroll_tax_f1",
        "repo_id": "ood-payroll-tax-withhold-12",
        "split": "ood_human",
        "domain": "payroll_tax",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "slack_pr_blurb",
        "scenario_kind": "single_fault",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1"],
        "fault_count": 1,
        "bundle": ArtifactBundle(
            repo_id="ood-payroll-tax-withhold-12",
            python_files=py12, openapi_yaml=oa12, sql_ddl=sql12,
            pytest_log="TOTAL 90 9 90%\n=== 40 passed, 0 failed, 1 skipped in 0.66s ===\n",
            git_diff="diff --git a/schema.sql b/schema.sql\n--- a/schema.sql\n+++ b/schema.sql\n@@ -4,1 +4,1 @@\n+    gross_cents BIGINT NOT NULL,\n",
        ).model_dump(mode="json"),
        "original_claims": orig12, "ground_truth_claims": gold12,
    })

    # -------------------------------------------------------------------------
    # 13: ehr_triage (Flask, 2 faults: PARAMETER name + RESPONSE_STATUS)
    # -------------------------------------------------------------------------
    py13 = {
        "app/triage/alerts.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "alerts_bp = Blueprint(\"alerts\", __name__, url_prefix=\"/ehr/v2\")\n\n"
            "@alerts_bp.route(\"/alerts\", methods=[\"POST\"])\n"
            "def dispatch_clinical_alert(ward_code: str, severity_tier: str) -> dict[str, object]:\n"
            "    return {\"ward\": ward_code, \"severity\": severity_tier}\n"
        ),
        **_aux_modules("ehr_triage", [
            "nurse_roster", "adt_feed_parser", "loinc_lookup",
            "dicom_thumb", "chart_audit", "consent_flag",
            "oxygen_threshold", "bed_turnaround",
        ]),
    }
    oa13 = _openapi_base(
        "EHR Alerts API", "2.0.0",
        {"hospitalJwt": {"type": "http", "scheme": "bearer"}},
        """  /ehr/v2/alerts:
    post:
      summary: Dispatch clinical alert
      security:
        - hospitalJwt: []
      parameters:
        - name: ward_code
          in: query
          required: true
          schema:
            type: string
        - name: severity_tier
          in: query
          required: true
          schema:
            type: string
      responses:
        "202":
          description: Accepted
""",
    )
    sql13 = """CREATE TABLE clinical_alerts (
    alert_id UUID PRIMARY KEY,
    ward_code VARCHAR(16) NOT NULL,
    severity_tier VARCHAR(16) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);
"""
    orig13 = [
        _claim("c1", "PARAMETER", "accepts priority_tier query param on POST /ehr/v2/alerts",
               "POST /ehr/v2/alerts",
               {"method": "POST", "path": "/ehr/v2/alerts", "name": "priority_tier", "in": "query", "type": "string", "required": True},
               "app/triage/alerts.py:6"),
        _claim("c2", "RESPONSE_STATUS", "returns 200 OK when alert is queued",
               "POST /ehr/v2/alerts",
               {"method": "POST", "path": "/ehr/v2/alerts", "status_code": 200},
               "openapi.yaml:18"),
        _claim("c3", "DB_SCHEMA", "clinical_alerts.ward_code is NOT NULL VARCHAR(16)",
               "clinical_alerts.ward_code",
               {"table": "clinical_alerts", "column": "ward_code", "type": "VARCHAR(16)", "not_null": True},
               "schema.sql:3"),
    ]
    gold13 = [
        {**orig13[0], "text": "accepts severity_tier query param on POST /ehr/v2/alerts", "attributes": {"method": "POST", "path": "/ehr/v2/alerts", "name": "severity_tier", "in": "query", "type": "string", "required": True}},
        {**orig13[1], "text": "returns 202 Accepted when alert is queued", "attributes": {"method": "POST", "path": "/ehr/v2/alerts", "status_code": 202}},
        orig13[2],
    ]
    scenarios.append({
        "sample_id": "ood_13_ehr_triage_f2",
        "repo_id": "ood-ehr-triage-alerts-13",
        "split": "ood_human",
        "domain": "ehr_triage",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "casual_pr_bullets",
        "scenario_kind": "multi_fault_2",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2"],
        "fault_count": 2,
        "bundle": ArtifactBundle(
            repo_id="ood-ehr-triage-alerts-13",
            python_files=py13, openapi_yaml=oa13, sql_ddl=sql13,
            pytest_log="TOTAL 80 12 85%\n=== 29 passed, 0 failed, 1 skipped in 0.59s ===\n",
            git_diff="diff --git a/app/triage/alerts.py b/app/triage/alerts.py\n--- a/app/triage/alerts.py\n+++ b/app/triage/alerts.py\n@@ -5,2 +5,2 @@\n+def dispatch_clinical_alert(ward_code: str, severity_tier: str) -> dict[str, object]:\n",
        ).model_dump(mode="json"),
        "original_claims": orig13, "ground_truth_claims": gold13,
    })

    # -------------------------------------------------------------------------
    # 14: ci_artifact_registry (Flask, 2 faults: ENDPOINT path + TEST_METRIC)
    # -------------------------------------------------------------------------
    py14 = {
        "app/registry/tags_bp.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "tags_bp = Blueprint(\"tags\", __name__, url_prefix=\"/registry/v2\")\n\n"
            "@tags_bp.route(\"/images/{name}/tags\", methods=[\"DELETE\"])\n"
            "def delete_image_tag(name: str, tag: str) -> dict[str, object]:\n"
            "    return {\"name\": name, \"tag\": tag}\n"
        ),
        **_aux_modules("ci_artifact_registry", [
            "oci_manifest_v2", "cosign_verify", "blob_proxy",
            "quota_enforcer", "webhook_relay", "audit_writer",
            "scan_runner", "cache_replicator",
        ]),
    }
    oa14 = _openapi_base(
        "Registry Tags API", "2.0.0",
        {"regKey": {"type": "apiKey", "in": "header", "name": "X-Reg-Key"}},
        """  /registry/v2/images/{name}/tags:
    delete:
      summary: Delete image tag
      security:
        - regKey: []
      parameters:
        - name: name
          in: path
          required: true
          schema:
            type: string
        - name: tag
          in: query
          required: true
          schema:
            type: string
      responses:
        "204":
          description: No Content
""",
    )
    sql14 = """CREATE TABLE image_tags (
    tag_id UUID PRIMARY KEY,
    image_name VARCHAR(128) NOT NULL,
    tag_label VARCHAR(64) NOT NULL,
    digest VARCHAR(80) NOT NULL
);
"""
    orig14 = [
        _claim("c1", "ENDPOINT", "DELETE /registry/v2/images/{name}/tag removes a tag",
               "DELETE /registry/v2/images/{name}/tag",
               {"method": "DELETE", "path": "/registry/v2/images/{name}/tag", "handler": "delete_image_tag"},
               "app/registry/tags_bp.py:5"),
        _claim("c2", "TEST_METRIC", "pytest passed 51, 0 failed, 3 skipped",
               "pytest_summary",
               {"passed": 51, "failed": 0, "skipped": 3, "errors": 0},
               "pytest.log:1"),
    ]
    gold14 = [
        {**orig14[0], "text": "DELETE /registry/v2/images/{name}/tags removes a tag", "target": "DELETE /registry/v2/images/{name}/tags", "attributes": {"method": "DELETE", "path": "/registry/v2/images/{name}/tags", "handler": "delete_image_tag"}},
        {**orig14[1], "text": "pytest passed 48, 1 failed, 3 skipped", "attributes": {"passed": 48, "failed": 1, "skipped": 3, "errors": 0}},
    ]
    scenarios.append({
        "sample_id": "ood_14_ci_artifact_registry_f2",
        "repo_id": "ood-ci-artifact-tags-14",
        "split": "ood_human",
        "domain": "ci_artifact_registry",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "terse_hotfix_note",
        "scenario_kind": "multi_fault_2",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2"],
        "fault_count": 2,
        "bundle": ArtifactBundle(
            repo_id="ood-ci-artifact-tags-14",
            python_files=py14, openapi_yaml=oa14, sql_ddl=sql14,
            pytest_log="TOTAL 96 14 85%\n=== 48 passed, 1 failed, 3 skipped in 1.12s ===\n",
            git_diff="diff --git a/app/registry/tags_bp.py b/app/registry/tags_bp.py\n--- a/app/registry/tags_bp.py\n+++ b/app/registry/tags_bp.py\n@@ -4,2 +4,2 @@\n+@tags_bp.route(\"/images/{name}/tags\", methods=[\"DELETE\"])\n",
        ).model_dump(mode="json"),
        "original_claims": orig14, "ground_truth_claims": gold14,
    })

    # -------------------------------------------------------------------------
    # 15: oauth2_idp (FastAPI, 2 faults: AUTH_GUARD + SYMBOL_SIGNATURE params)
    # -------------------------------------------------------------------------
    py15 = {
        "app/api/clients.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter, Depends\n"
            "router = APIRouter(prefix=\"/idp/v1\", tags=[\"clients\"])\n\n"
            "def require_idp_admin() -> str:\n"
            "    return \"admin\"\n\n"
            "@router.post(\"/clients\", status_code=201)\n"
            "async def register_oauth_client(\n"
            "    display_name: str,\n"
            "    admin: str = Depends(require_idp_admin),\n"
            ") -> dict[str, object]:\n"
            "    return {\"name\": display_name, \"admin\": admin}\n"
        ),
        "app/services/secret_service.py": (
            "from __future__ import annotations\n"
            "class ClientSecretManager:\n"
            "    def rotate_secret(self, client_id: str, grace_seconds: int = 3600) -> str:\n"
            "        return f\"{client_id}:{grace_seconds}\"\n"
        ),
        **_aux_modules("oauth2_idp", [
            "token_introspect", "scope_matcher", "grant_policy",
            "passwordless_email", "webauthn_helper", "audit_event_bus",
            "rate_limiter_ip", "key_pem_loader", "logout_fanout",
        ]),
    }
    oa15 = _openapi_base(
        "OAuth2 Client Admin API", "1.0.0",
        {"idpAdminJwt": {"type": "http", "scheme": "bearer"}},
        """  /idp/v1/clients:
    post:
      summary: Register OAuth client
      security:
        - idpAdminJwt: []
      parameters:
        - name: display_name
          in: query
          required: true
          schema:
            type: string
      responses:
        "201":
          description: Created
""",
    )
    sql15 = """CREATE TABLE oauth_clients (
    client_id VARCHAR(64) PRIMARY KEY,
    display_name VARCHAR(128) NOT NULL,
    secret_hash VARCHAR(128) NOT NULL
);
"""
    orig15 = [
        _claim("c1", "AUTH_GUARD", "POST /idp/v1/clients checks verify_tenant_owner",
               "POST /idp/v1/clients",
               {"method": "POST", "path": "/idp/v1/clients", "auth_guard": "verify_tenant_owner"},
               "app/api/clients.py:11"),
        _claim("c2", "SYMBOL_SIGNATURE", "ClientSecretManager.rotate_secret takes (client_id, ttl_minutes)",
               "ClientSecretManager.rotate_secret",
               {"qualname": "ClientSecretManager.rotate_secret", "is_async": False, "param_names": ["client_id", "ttl_minutes"], "return_type": "str"},
               "app/services/secret_service.py:3"),
        _claim("c3", "RESPONSE_STATUS", "POST /idp/v1/clients returns 201",
               "POST /idp/v1/clients",
               {"method": "POST", "path": "/idp/v1/clients", "status_code": 201},
               "app/api/clients.py:8"),
    ]
    gold15 = [
        {**orig15[0], "text": "POST /idp/v1/clients checks require_idp_admin", "attributes": {"method": "POST", "path": "/idp/v1/clients", "auth_guard": "require_idp_admin"}},
        {**orig15[1], "text": "ClientSecretManager.rotate_secret takes (client_id, grace_seconds)", "attributes": {"qualname": "ClientSecretManager.rotate_secret", "is_async": False, "param_names": ["client_id", "grace_seconds"], "return_type": "str"}},
        orig15[2],
    ]
    scenarios.append({
        "sample_id": "ood_15_oauth2_idp_f2",
        "repo_id": "ood-oauth2-idp-clients-15",
        "split": "ood_human",
        "domain": "oauth2_idp",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "rfc_summary",
        "scenario_kind": "multi_fault_2",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2"],
        "fault_count": 2,
        "bundle": ArtifactBundle(
            repo_id="ood-oauth2-idp-clients-15",
            python_files=py15, openapi_yaml=oa15, sql_ddl=sql15,
            pytest_log="TOTAL 108 13 88%\n=== 46 passed, 0 failed, 1 skipped in 0.93s ===\n",
            git_diff="diff --git a/app/services/secret_service.py b/app/services/secret_service.py\n--- a/app/services/secret_service.py\n+++ b/app/services/secret_service.py\n@@ -2,2 +2,2 @@\n+    def rotate_secret(self, client_id: str, grace_seconds: int = 3600) -> str:\n",
        ).model_dump(mode="json"),
        "original_claims": orig15, "ground_truth_claims": gold15,
    })

    # -------------------------------------------------------------------------
    # 16: ml_feature_store (Flask, 2 faults: DB_SCHEMA not_null + DB_INDEX unique)
    # -------------------------------------------------------------------------
    py16 = {
        "app/features/views_bp.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "fs_bp = Blueprint(\"fs\", __name__, url_prefix=\"/fs/v1\")\n\n"
            "@fs_bp.route(\"/views/{view_name}\", methods=[\"GET\"])\n"
            "def get_feature_view(view_name: str) -> dict[str, object]:\n"
            "    return {\"view_name\": view_name}\n"
        ),
        **_aux_modules("ml_feature_store", [
            "arrow_ipc_reader", "online_fallback", "staleness_monitor",
            "embedding_norm", "bq_sink", "spark_conf_gen",
            "feature_hash", "batch_backfill",
        ]),
    }
    oa16 = _openapi_base(
        "Feature Views API", "1.0.0",
        {"mlToken": {"type": "http", "scheme": "bearer"}},
        """  /fs/v1/views/{view_name}:
    get:
      summary: Describe feature view
      security:
        - mlToken: []
      parameters:
        - name: view_name
          in: path
          required: true
          schema:
            type: string
      responses:
        "200":
          description: OK
""",
    )
    sql16 = """CREATE TABLE feature_view_defs (
    view_id UUID PRIMARY KEY,
    view_name VARCHAR(64) NOT NULL,
    owner_team VARCHAR(64),
    ttl_seconds INTEGER NOT NULL
);
CREATE INDEX ix_fv_owner_name ON feature_view_defs (owner_team, view_name);
"""
    orig16 = [
        _claim("c1", "DB_SCHEMA", "feature_view_defs.owner_team is NOT NULL VARCHAR(64)",
               "feature_view_defs.owner_team",
               {"table": "feature_view_defs", "column": "owner_team", "type": "VARCHAR(64)", "not_null": True},
               "schema.sql:4"),
        _claim("c2", "DB_INDEX", "ix_fv_owner_name is a UNIQUE index on (owner_team, view_name)",
               "ix_fv_owner_name",
               {"index_name": "ix_fv_owner_name", "table": "feature_view_defs", "columns": ["owner_team", "view_name"], "unique": True},
               "schema.sql:7"),
    ]
    gold16 = [
        {**orig16[0], "text": "feature_view_defs.owner_team is nullable VARCHAR(64)", "attributes": {"table": "feature_view_defs", "column": "owner_team", "type": "VARCHAR(64)", "not_null": False}},
        {**orig16[1], "text": "ix_fv_owner_name is a non-unique index on (owner_team, view_name)", "attributes": {"index_name": "ix_fv_owner_name", "table": "feature_view_defs", "columns": ["owner_team", "view_name"], "unique": False}},
    ]
    scenarios.append({
        "sample_id": "ood_16_ml_feature_store_f2",
        "repo_id": "ood-ml-feature-views-16",
        "split": "ood_human",
        "domain": "ml_feature_store",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "slack_pr_blurb",
        "scenario_kind": "multi_fault_2",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2"],
        "fault_count": 2,
        "bundle": ArtifactBundle(
            repo_id="ood-ml-feature-views-16",
            python_files=py16, openapi_yaml=oa16, sql_ddl=sql16,
            pytest_log="TOTAL 75 12 84%\n=== 27 passed, 0 failed, 0 skipped in 0.44s ===\n",
            git_diff="diff --git a/schema.sql b/schema.sql\n--- a/schema.sql\n+++ b/schema.sql\n@@ -6,1 +6,1 @@\n+CREATE INDEX ix_fv_owner_name ON feature_view_defs (owner_team, view_name);\n",
        ).model_dump(mode="json"),
        "original_claims": orig16, "ground_truth_claims": gold16,
    })

    # -------------------------------------------------------------------------
    # 17: notification_hub (FastAPI, 2 faults: RESPONSE_STATUS + PARAMETER type)
    # -------------------------------------------------------------------------
    py17 = {
        "app/api/subscriptions.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter, Query\n"
            "router = APIRouter(prefix=\"/notify/v1\", tags=[\"subscriptions\"])\n\n"
            "@router.delete(\"/channels/{channel_id}\", status_code=204)\n"
            "async def remove_channel(channel_id: str, hard_delete: bool = Query(default=False)) -> None:\n"
            "    return None\n"
        ),
        **_aux_modules("notification_hub", [
            "apns_payload", "fcm_batcher", "ses_bounce_parser",
            "sms_dlr_handler", "template_i18n", "quiet_hours_check",
            "digest_scheduler", "unsubscribe_signer", "delivery_metrics",
        ]),
    }
    oa17 = _openapi_base(
        "Notification Hub API", "1.4.0",
        {"hubBearer": {"type": "http", "scheme": "bearer"}},
        """  /notify/v1/channels/{channel_id}:
    delete:
      summary: Remove notification channel
      security:
        - hubBearer: []
      parameters:
        - name: channel_id
          in: path
          required: true
          schema:
            type: string
        - name: hard_delete
          in: query
          required: false
          schema:
            type: boolean
      responses:
        "204":
          description: No Content
""",
    )
    sql17 = """CREATE TABLE notify_channels (
    channel_id UUID PRIMARY KEY,
    user_id UUID NOT NULL,
    kind VARCHAR(16) NOT NULL,
    enabled BOOLEAN NOT NULL
);
"""
    orig17 = [
        _claim("c1", "RESPONSE_STATUS", "DELETE /notify/v1/channels/{channel_id} returns 200",
               "DELETE /notify/v1/channels/{channel_id}",
               {"method": "DELETE", "path": "/notify/v1/channels/{channel_id}", "status_code": 200},
               "app/api/subscriptions.py:5"),
        _claim("c2", "PARAMETER", "hard_delete query param is a string flag",
               "DELETE /notify/v1/channels/{channel_id}",
               {"method": "DELETE", "path": "/notify/v1/channels/{channel_id}", "name": "hard_delete", "in": "query", "type": "string", "required": False},
               "app/api/subscriptions.py:6"),
    ]
    gold17 = [
        {**orig17[0], "text": "DELETE /notify/v1/channels/{channel_id} returns 204", "attributes": {"method": "DELETE", "path": "/notify/v1/channels/{channel_id}", "status_code": 204}},
        {**orig17[1], "text": "hard_delete query param is a boolean flag", "attributes": {"method": "DELETE", "path": "/notify/v1/channels/{channel_id}", "name": "hard_delete", "in": "query", "type": "boolean", "required": False}},
    ]
    scenarios.append({
        "sample_id": "ood_17_notification_hub_f2",
        "repo_id": "ood-notification-hub-ch-17",
        "split": "ood_human",
        "domain": "notification_hub",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "casual_pr_bullets",
        "scenario_kind": "multi_fault_2",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2"],
        "fault_count": 2,
        "bundle": ArtifactBundle(
            repo_id="ood-notification-hub-ch-17",
            python_files=py17, openapi_yaml=oa17, sql_ddl=sql17,
            pytest_log="TOTAL 82 9 89%\n=== 33 passed, 0 failed, 1 skipped in 0.63s ===\n",
            git_diff="diff --git a/app/api/subscriptions.py b/app/api/subscriptions.py\n--- a/app/api/subscriptions.py\n+++ b/app/api/subscriptions.py\n@@ -4,2 +4,2 @@\n+@router.delete(\"/channels/{channel_id}\", status_code=204)\n",
        ).model_dump(mode="json"),
        "original_claims": orig17, "ground_truth_claims": gold17,
    })

    # -------------------------------------------------------------------------
    # 18: video_transcoder (FastAPI, 2 faults: SYMBOL_SIGNATURE ret + TEST_METRIC cov)
    # -------------------------------------------------------------------------
    py18 = {
        "app/api/jobs.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter\n"
            "router = APIRouter(prefix=\"/media/v1\", tags=[\"transcode\"])\n\n"
            "@router.post(\"/jobs\", status_code=202)\n"
            "async def submit_transcode(source_uri: str, profile: str = \"hls_1080p\") -> dict[str, object]:\n"
            "    return {\"uri\": source_uri, \"profile\": profile}\n"
        ),
        "app/pipeline/ffmpeg_planner.py": (
            "from __future__ import annotations\n"
            "class LadderPlanner:\n"
            "    def build_renditions(self, height: int, fps: int = 30) -> list[dict[str, int]]:\n"
            "        return [{\"height\": height, \"fps\": fps}]\n"
        ),
        **_aux_modules("video_transcoder", [
            "audio_loudnorm", "gop_calculator", "thumbnail_sprite",
            "hls_manifest_gen", "dash_mpd_writer", "gpu_slot_pool",
            "subtitle_srt_fix", "codec_probe", "cdn_uploader",
        ]),
    }
    oa18 = _openapi_base(
        "Video Transcoder API", "1.0.0",
        {"mediaToken": {"type": "http", "scheme": "bearer"}},
        """  /media/v1/jobs:
    post:
      summary: Submit transcode job
      security:
        - mediaToken: []
      parameters:
        - name: source_uri
          in: query
          required: true
          schema:
            type: string
        - name: profile
          in: query
          required: false
          schema:
            type: string
      responses:
        "202":
          description: Accepted
""",
    )
    sql18 = """CREATE TABLE transcode_jobs (
    job_id UUID PRIMARY KEY,
    source_uri TEXT NOT NULL,
    profile VARCHAR(32) NOT NULL,
    state VARCHAR(24) NOT NULL
);
"""
    orig18 = [
        _claim("c1", "SYMBOL_SIGNATURE", "LadderPlanner.build_renditions returns list[str]",
               "LadderPlanner.build_renditions",
               {"qualname": "LadderPlanner.build_renditions", "is_async": False, "param_names": ["height", "fps"], "return_type": "list[str]"},
               "app/pipeline/ffmpeg_planner.py:3"),
        _claim("c2", "TEST_METRIC", "coverage bumped up to 90% on this PR (36 passed, 0 failed)",
               "pytest_summary",
               {"passed": 36, "failed": 0, "skipped": 0, "errors": 0, "coverage_pct": 90.0},
               "pytest.log:1"),
    ]
    gold18 = [
        {**orig18[0], "text": "LadderPlanner.build_renditions returns list[dict[str, int]]", "attributes": {"qualname": "LadderPlanner.build_renditions", "is_async": False, "param_names": ["height", "fps"], "return_type": "list[dict[str, int]]"}},
        {**orig18[1], "text": "coverage is 78.0% on this PR (36 passed, 0 failed)", "attributes": {"passed": 36, "failed": 0, "skipped": 0, "errors": 0, "coverage_pct": 78.0}},
    ]
    scenarios.append({
        "sample_id": "ood_18_video_transcoder_f2",
        "repo_id": "ood-video-transcoder-18",
        "split": "ood_human",
        "domain": "video_transcoder",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "terse_hotfix_note",
        "scenario_kind": "multi_fault_2",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2"],
        "fault_count": 2,
        "bundle": ArtifactBundle(
            repo_id="ood-video-transcoder-18",
            python_files=py18, openapi_yaml=oa18, sql_ddl=sql18,
            pytest_log="TOTAL 112 25 78%\n=== 36 passed, 0 failed, 0 skipped in 1.44s ===\n",
            git_diff="diff --git a/app/pipeline/ffmpeg_planner.py b/app/pipeline/ffmpeg_planner.py\n--- a/app/pipeline/ffmpeg_planner.py\n+++ b/app/pipeline/ffmpeg_planner.py\n@@ -2,2 +2,2 @@\n+    def build_renditions(self, height: int, fps: int = 30) -> list[dict[str, int]]:\n",
        ).model_dump(mode="json"),
        "original_claims": orig18, "ground_truth_claims": gold18,
    })

    # -------------------------------------------------------------------------
    # 19: cdn_edge_routing (FastAPI, 2 faults: ENDPOINT handler + AUTH_GUARD public)
    # -------------------------------------------------------------------------
    py19 = {
        "app/api/origins.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter, Depends\n"
            "router = APIRouter(prefix=\"/edge/v2\", tags=[\"origins\"])\n\n"
            "def require_netops_role() -> str:\n"
            "    return \"netops\"\n\n"
            "@router.put(\"/origins/{origin_id}/weights\", status_code=200)\n"
            "async def update_origin_weights(\n"
            "    origin_id: str,\n"
            "    weight: int,\n"
            "    actor: str = Depends(require_netops_role),\n"
            ") -> dict[str, object]:\n"
            "    return {\"origin_id\": origin_id, \"weight\": weight, \"actor\": actor}\n"
        ),
        **_aux_modules("cdn_edge_routing", [
            "healthcheck_prober", "stale_while_revalidate", "esi_parser",
            "bot_score_filter", "quic_alt_svc", "ip_reputation",
            "pop_drain_tool", "route_canary", "traffic_split",
        ]),
    }
    oa19 = _openapi_base(
        "CDN Origins API", "2.0.0",
        {"netopsJwt": {"type": "http", "scheme": "bearer"}},
        """  /edge/v2/origins/{origin_id}/weights:
    put:
      summary: Update origin traffic weights
      security:
        - netopsJwt: []
      parameters:
        - name: origin_id
          in: path
          required: true
          schema:
            type: string
        - name: weight
          in: query
          required: true
          schema:
            type: integer
      responses:
        "200":
          description: OK
""",
    )
    sql19 = """CREATE TABLE origin_weights (
    origin_id UUID PRIMARY KEY,
    pop_code VARCHAR(16) NOT NULL,
    weight SMALLINT NOT NULL
);
"""
    orig19 = [
        _claim("c1", "ENDPOINT", "PUT /edge/v2/origins/{origin_id}/weights runs set_origin_weight",
               "PUT /edge/v2/origins/{origin_id}/weights",
               {"method": "PUT", "path": "/edge/v2/origins/{origin_id}/weights", "handler": "set_origin_weight"},
               "app/api/origins.py:8"),
        _claim("c2", "AUTH_GUARD", "left this endpoint public/unauthenticated for internal healthchecks",
               "PUT /edge/v2/origins/{origin_id}/weights",
               {"method": "PUT", "path": "/edge/v2/origins/{origin_id}/weights", "required": False},
               "app/api/origins.py:12"),
    ]
    gold19 = [
        {**orig19[0], "text": "PUT /edge/v2/origins/{origin_id}/weights runs update_origin_weights", "attributes": {"method": "PUT", "path": "/edge/v2/origins/{origin_id}/weights", "handler": "update_origin_weights"}},
        {**orig19[1], "text": "protected by require_netops_role dependency", "attributes": {"method": "PUT", "path": "/edge/v2/origins/{origin_id}/weights", "auth_guard": "require_netops_role", "required": True}},
    ]
    scenarios.append({
        "sample_id": "ood_19_cdn_edge_routing_f2",
        "repo_id": "ood-cdn-edge-origins-19",
        "split": "ood_human",
        "domain": "cdn_edge_routing",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "rfc_summary",
        "scenario_kind": "multi_fault_2",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2"],
        "fault_count": 2,
        "bundle": ArtifactBundle(
            repo_id="ood-cdn-edge-origins-19",
            python_files=py19, openapi_yaml=oa19, sql_ddl=sql19,
            pytest_log="TOTAL 90 14 84%\n=== 38 passed, 0 failed, 1 skipped in 0.71s ===\n",
            git_diff="diff --git a/app/api/origins.py b/app/api/origins.py\n--- a/app/api/origins.py\n+++ b/app/api/origins.py\n@@ -7,2 +7,2 @@\n+@router.put(\"/origins/{origin_id}/weights\", status_code=200)\n",
        ).model_dump(mode="json"),
        "original_claims": orig19, "ground_truth_claims": gold19,
    })

    # -------------------------------------------------------------------------
    # 20: ecommerce_checkout (Flask, 3 faults: RESPONSE_STATUS + DB_SCHEMA FK + TEST_METRIC)
    # -------------------------------------------------------------------------
    py20 = {
        "app/shop/refunds.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "refund_bp = Blueprint(\"refunds\", __name__, url_prefix=\"/shop/v2\")\n\n"
            "@refund_bp.route(\"/orders/{order_id}/refunds\", methods=[\"POST\"])\n"
            "def issue_refund(order_id: str, amount_cents: int) -> dict[str, object]:\n"
            "    return {\"order_id\": order_id, \"amount_cents\": amount_cents}\n"
        ),
        **_aux_modules("ecommerce_checkout", [
            "psp_adapter", "dispute_tracker", "loyalty_points",
            "invoice_credit", "tax_reversal", "currency_round",
            "email_receipt", "ledger_posting",
        ]),
    }
    oa20 = _openapi_base(
        "Shop Refunds API", "2.0.0",
        {"shopApiKey": {"type": "apiKey", "in": "header", "name": "X-Shop-Key"}},
        """  /shop/v2/orders/{order_id}/refunds:
    post:
      summary: Issue order refund
      security:
        - shopApiKey: []
      parameters:
        - name: order_id
          in: path
          required: true
          schema:
            type: string
        - name: amount_cents
          in: query
          required: true
          schema:
            type: integer
      responses:
        "201":
          description: Created
""",
    )
    sql20 = """CREATE TABLE shop_orders (
    order_id UUID PRIMARY KEY,
    buyer_id UUID NOT NULL,
    total_cents BIGINT NOT NULL
);

CREATE TABLE order_refunds (
    refund_id UUID PRIMARY KEY,
    order_id UUID NOT NULL,
    amount_cents BIGINT NOT NULL,
    FOREIGN KEY (order_id) REFERENCES shop_orders(order_id)
);
"""
    orig20 = [
        _claim("c1", "RESPONSE_STATUS", "POST /shop/v2/orders/{order_id}/refunds returns 200",
               "POST /shop/v2/orders/{order_id}/refunds",
               {"method": "POST", "path": "/shop/v2/orders/{order_id}/refunds", "status_code": 200},
               "openapi.yaml:18"),
        _claim("c2", "DB_SCHEMA", "order_refunds.order_id references checkout_orders.order_id",
               "order_refunds.order_id",
               {"table": "order_refunds", "column": "order_id", "references": "checkout_orders.order_id"},
               "schema.sql:11"),
        _claim("c3", "TEST_METRIC", "suite passed: 42 passed, 0 failed, 88.0% coverage",
               "pytest_summary",
               {"passed": 42, "failed": 0, "skipped": 0, "errors": 0, "coverage_pct": 88.0},
               "pytest.log:1"),
    ]
    gold20 = [
        {**orig20[0], "text": "POST /shop/v2/orders/{order_id}/refunds returns 201", "attributes": {"method": "POST", "path": "/shop/v2/orders/{order_id}/refunds", "status_code": 201}},
        {**orig20[1], "text": "order_refunds.order_id references shop_orders.order_id", "attributes": {"table": "order_refunds", "column": "order_id", "references": "shop_orders.order_id"}},
        {**orig20[2], "text": "suite result: 39 passed, 3 failed, 81.0% coverage", "attributes": {"passed": 39, "failed": 3, "skipped": 0, "errors": 0, "coverage_pct": 81.0}},
    ]
    scenarios.append({
        "sample_id": "ood_20_ecommerce_checkout_f3",
        "repo_id": "ood-ecommerce-refunds-20",
        "split": "ood_human",
        "domain": "ecommerce_checkout",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "casual_pr_bullets",
        "scenario_kind": "multi_fault_3",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2", "c3"],
        "fault_count": 3,
        "bundle": ArtifactBundle(
            repo_id="ood-ecommerce-refunds-20",
            python_files=py20, openapi_yaml=oa20, sql_ddl=sql20,
            pytest_log="TOTAL 130 25 81%\n=== 39 passed, 3 failed, 0 skipped in 1.62s ===\n",
            git_diff="diff --git a/app/shop/refunds.py b/app/shop/refunds.py\n--- a/app/shop/refunds.py\n+++ b/app/shop/refunds.py\n@@ -4,3 +4,4 @@\n+def issue_refund(order_id: str, amount_cents: int) -> dict[str, object]:\n",
        ).model_dump(mode="json"),
        "original_claims": orig20, "ground_truth_claims": gold20,
    })

    # -------------------------------------------------------------------------
    # 21: k8s_operator (Flask, 3 faults: ENDPOINT method + PARAMETER req + SYMBOL async)
    # -------------------------------------------------------------------------
    py21 = {
        "app/k8s/hooks.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "k8s_bp = Blueprint(\"k8s\", __name__, url_prefix=\"/operator/v2\")\n\n"
            "@k8s_bp.route(\"/leases/{name}\", methods=[\"DELETE\"])\n"
            "def release_lease(name: str, holder_id: str) -> dict[str, object]:\n"
            "    return {\"name\": name, \"holder_id\": holder_id}\n"
        ),
        "app/k8s/leases.py": (
            "from __future__ import annotations\n"
            "class LeaseController:\n"
            "    def renew_lease(self, name: str, ttl_seconds: int) -> bool:\n"
            "        return ttl_seconds > 0\n"
        ),
        **_aux_modules("k8s_operator", [
            "informer_cache", "workqueue_rate", "admission_patch",
            "rbac_checker", "secret_watcher", "node_taint_util",
            "status_subres", "event_dedup",
        ]),
    }
    oa21 = _openapi_base(
        "K8s Lease API", "2.0.0",
        {"k8sJwt": {"type": "http", "scheme": "bearer"}},
        """  /operator/v2/leases/{name}:
    delete:
      summary: Release controller lease
      security:
        - k8sJwt: []
      parameters:
        - name: name
          in: path
          required: true
          schema:
            type: string
        - name: holder_id
          in: query
          required: true
          schema:
            type: string
      responses:
        "204":
          description: No Content
""",
    )
    sql21 = """CREATE TABLE controller_leases (
    lease_name VARCHAR(128) PRIMARY KEY,
    holder_id VARCHAR(128) NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL
);
"""
    orig21 = [
        _claim("c1", "ENDPOINT", "POST /operator/v2/leases/{name} releases the leader lease",
               "POST /operator/v2/leases/{name}",
               {"method": "POST", "path": "/operator/v2/leases/{name}", "handler": "release_lease"},
               "app/k8s/hooks.py:5"),
        _claim("c2", "PARAMETER", "holder_id query param is optional on release_lease",
               "DELETE /operator/v2/leases/{name}",
               {"method": "DELETE", "path": "/operator/v2/leases/{name}", "name": "holder_id", "in": "query", "type": "string", "required": False},
               "app/k8s/hooks.py:6"),
        _claim("c3", "SYMBOL_SIGNATURE", "LeaseController.renew_lease is async def returning bool",
               "LeaseController.renew_lease",
               {"qualname": "LeaseController.renew_lease", "is_async": True, "param_names": ["name", "ttl_seconds"], "return_type": "bool"},
               "app/k8s/leases.py:3"),
    ]
    gold21 = [
        {**orig21[0], "text": "DELETE /operator/v2/leases/{name} releases the leader lease", "target": "DELETE /operator/v2/leases/{name}", "attributes": {"method": "DELETE", "path": "/operator/v2/leases/{name}", "handler": "release_lease"}},
        {**orig21[1], "text": "holder_id query param is required on release_lease", "attributes": {"method": "DELETE", "path": "/operator/v2/leases/{name}", "name": "holder_id", "in": "query", "type": "string", "required": True}},
        {**orig21[2], "text": "LeaseController.renew_lease is sync def returning bool", "attributes": {"qualname": "LeaseController.renew_lease", "is_async": False, "param_names": ["name", "ttl_seconds"], "return_type": "bool"}},
    ]
    scenarios.append({
        "sample_id": "ood_21_k8s_operator_f3",
        "repo_id": "ood-k8s-operator-leases-21",
        "split": "ood_human",
        "domain": "k8s_operator",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "terse_hotfix_note",
        "scenario_kind": "multi_fault_3",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2", "c3"],
        "fault_count": 3,
        "bundle": ArtifactBundle(
            repo_id="ood-k8s-operator-leases-21",
            python_files=py21, openapi_yaml=oa21, sql_ddl=sql21,
            pytest_log="TOTAL 98 15 85%\n=== 43 passed, 0 failed, 1 skipped in 0.85s ===\n",
            git_diff="diff --git a/app/k8s/hooks.py b/app/k8s/hooks.py\n--- a/app/k8s/hooks.py\n+++ b/app/k8s/hooks.py\n@@ -4,2 +4,2 @@\n+@k8s_bp.route(\"/leases/{name}\", methods=[\"DELETE\"])\n",
        ).model_dump(mode="json"),
        "original_claims": orig21, "ground_truth_claims": gold21,
    })

    # -------------------------------------------------------------------------
    # 22: notification_hub (Flask, 3 faults: AUTH_GUARD + DB_INDEX + DB_SCHEMA type)
    # -------------------------------------------------------------------------
    py22 = {
        "app/notify/templates_bp.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "tpl_bp = Blueprint(\"tpl\", __name__, url_prefix=\"/notify/v2\")\n\n"
            "@tpl_bp.route(\"/templates/{slug}\", methods=[\"PUT\"])\n"
            "def upsert_template(slug: str, locale: str) -> dict[str, object]:\n"
            "    return {\"slug\": slug, \"locale\": locale}\n"
        ),
        **_aux_modules("notification_hub", [
            "mjml_compiler", "push_badge_sync", "webhook_backoff",
            "bounce_classifier", "sender_reputation", "suppression_list",
            "locale_fallback", "rate_window",
        ]),
    }
    oa22 = _openapi_base(
        "Notification Templates API", "2.0.0",
        {"tplAdminKey": {"type": "apiKey", "in": "header", "name": "X-Tpl-Admin"}},
        """  /notify/v2/templates/{slug}:
    put:
      summary: Upsert notification template
      security:
        - tplAdminKey: []
      parameters:
        - name: slug
          in: path
          required: true
          schema:
            type: string
        - name: locale
          in: query
          required: true
          schema:
            type: string
      responses:
        "200":
          description: OK
""",
    )
    sql22 = """CREATE TABLE notify_templates (
    template_id UUID PRIMARY KEY,
    slug VARCHAR(64) NOT NULL,
    locale VARCHAR(12) NOT NULL,
    version_no SMALLINT NOT NULL,
    body_text TEXT NOT NULL
);
CREATE UNIQUE INDEX uq_tpl_slug_locale ON notify_templates (slug, locale);
"""
    orig22 = [
        _claim("c1", "AUTH_GUARD", "PUT /notify/v2/templates/{slug} is secured by bearerJwt",
               "PUT /notify/v2/templates/{slug}",
               {"method": "PUT", "path": "/notify/v2/templates/{slug}", "auth_guard": "bearerJwt"},
               "openapi.yaml:10"),
        _claim("c2", "DB_INDEX", "uq_tpl_slug_locale indexes (locale, slug) uniquely",
               "uq_tpl_slug_locale",
               {"index_name": "uq_tpl_slug_locale", "table": "notify_templates", "columns": ["locale", "slug"], "unique": True},
               "schema.sql:8"),
        _claim("c3", "DB_SCHEMA", "notify_templates.version_no is INTEGER NOT NULL",
               "notify_templates.version_no",
               {"table": "notify_templates", "column": "version_no", "type": "INTEGER", "not_null": True},
               "schema.sql:5"),
    ]
    gold22 = [
        {**orig22[0], "text": "PUT /notify/v2/templates/{slug} is secured by tplAdminKey", "attributes": {"method": "PUT", "path": "/notify/v2/templates/{slug}", "auth_guard": "tplAdminKey"}},
        {**orig22[1], "text": "uq_tpl_slug_locale indexes (slug, locale) uniquely", "attributes": {"index_name": "uq_tpl_slug_locale", "table": "notify_templates", "columns": ["slug", "locale"], "unique": True}},
        {**orig22[2], "text": "notify_templates.version_no is SMALLINT NOT NULL", "attributes": {"table": "notify_templates", "column": "version_no", "type": "SMALLINT", "not_null": True}},
    ]
    scenarios.append({
        "sample_id": "ood_22_notification_hub_f3",
        "repo_id": "ood-notification-templates-22",
        "split": "ood_human",
        "domain": "notification_hub",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "slack_pr_blurb",
        "scenario_kind": "multi_fault_3",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2", "c3"],
        "fault_count": 3,
        "bundle": ArtifactBundle(
            repo_id="ood-notification-templates-22",
            python_files=py22, openapi_yaml=oa22, sql_ddl=sql22,
            pytest_log="TOTAL 85 11 87%\n=== 35 passed, 0 failed, 0 skipped in 0.67s ===\n",
            git_diff="diff --git a/schema.sql b/schema.sql\n--- a/schema.sql\n+++ b/schema.sql\n@@ -7,1 +7,1 @@\n+CREATE UNIQUE INDEX uq_tpl_slug_locale ON notify_templates (slug, locale);\n",
        ).model_dump(mode="json"),
        "original_claims": orig22, "ground_truth_claims": gold22,
    })

    # -------------------------------------------------------------------------
    # 23: payroll_tax (FastAPI, 4 faults: ENDPOINT + RESPONSE_STATUS + DB_SCHEMA + AUTH_GUARD)
    # -------------------------------------------------------------------------
    py23 = {
        "app/api/filings.py": (
            "from __future__ import annotations\n"
            "from fastapi import APIRouter, Depends\n"
            "router = APIRouter(prefix=\"/payroll/v2\", tags=[\"filings\"])\n\n"
            "def require_payroll_officer() -> str:\n"
            "    return \"officer\"\n\n"
            "@router.post(\"/filings\", status_code=202)\n"
            "async def submit_quarterly_filing(\n"
            "    employer_ein: str,\n"
            "    quarter: str,\n"
            "    actor: str = Depends(require_payroll_officer),\n"
            ") -> dict[str, object]:\n"
            "    return {\"ein\": employer_ein, \"quarter\": quarter, \"actor\": actor}\n"
        ),
        **_aux_modules("payroll_tax", [
            "irs_941_xml", "sui_rate_loader", "local_tax_geo",
            "direct_deposit_batch", "reversal_journal", "audit_archive",
            "benefit_pretax", "year_end_1099", "cutoff_calendar",
        ]),
    }
    oa23 = _openapi_base(
        "Payroll Filings API", "2.0.0",
        {"payrollOfficerJwt": {"type": "http", "scheme": "bearer"}},
        """  /payroll/v2/filings:
    post:
      summary: Submit quarterly tax filing
      security:
        - payrollOfficerJwt: []
      parameters:
        - name: employer_ein
          in: query
          required: true
          schema:
            type: string
        - name: quarter
          in: query
          required: true
          schema:
            type: string
      responses:
        "202":
          description: Accepted
""",
    )
    sql23 = """CREATE TABLE tax_filings (
    filing_id UUID PRIMARY KEY,
    employer_ein VARCHAR(20) NOT NULL,
    quarter VARCHAR(8) NOT NULL,
    submitted_by VARCHAR(64),
    submitted_at TIMESTAMPTZ NOT NULL
);
"""
    orig23 = [
        _claim("c1", "ENDPOINT", "PUT /payroll/v2/filings handled by submit_quarterly_filing",
               "PUT /payroll/v2/filings",
               {"method": "PUT", "path": "/payroll/v2/filings", "handler": "submit_quarterly_filing"},
               "app/api/filings.py:8"),
        _claim("c2", "RESPONSE_STATUS", "filing endpoint responds 201 Created immediately",
               "POST /payroll/v2/filings",
               {"method": "POST", "path": "/payroll/v2/filings", "status_code": 201},
               "app/api/filings.py:8"),
        _claim("c3", "DB_SCHEMA", "tax_filings.submitted_by is NOT NULL VARCHAR(64)",
               "tax_filings.submitted_by",
               {"table": "tax_filings", "column": "submitted_by", "type": "VARCHAR(64)", "not_null": True},
               "schema.sql:5"),
        _claim("c4", "AUTH_GUARD", "requires require_finance_viewer dependency",
               "POST /payroll/v2/filings",
               {"method": "POST", "path": "/payroll/v2/filings", "auth_guard": "require_finance_viewer"},
               "app/api/filings.py:12"),
    ]
    gold23 = [
        {**orig23[0], "text": "POST /payroll/v2/filings handled by submit_quarterly_filing", "target": "POST /payroll/v2/filings", "attributes": {"method": "POST", "path": "/payroll/v2/filings", "handler": "submit_quarterly_filing"}},
        {**orig23[1], "text": "filing endpoint responds 202 Accepted", "attributes": {"method": "POST", "path": "/payroll/v2/filings", "status_code": 202}},
        {**orig23[2], "text": "tax_filings.submitted_by is nullable VARCHAR(64)", "attributes": {"table": "tax_filings", "column": "submitted_by", "type": "VARCHAR(64)", "not_null": False}},
        {**orig23[3], "text": "requires require_payroll_officer dependency", "attributes": {"method": "POST", "path": "/payroll/v2/filings", "auth_guard": "require_payroll_officer"}},
    ]
    scenarios.append({
        "sample_id": "ood_23_payroll_tax_f4",
        "repo_id": "ood-payroll-tax-filings-23",
        "split": "ood_human",
        "domain": "payroll_tax",
        "framework": "fastapi",
        "openapi_version": "3.0.3",
        "prose_style": "rfc_summary",
        "scenario_kind": "multi_fault_4",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2", "c3", "c4"],
        "fault_count": 4,
        "bundle": ArtifactBundle(
            repo_id="ood-payroll-tax-filings-23",
            python_files=py23, openapi_yaml=oa23, sql_ddl=sql23,
            pytest_log="TOTAL 115 16 86%\n=== 49 passed, 0 failed, 2 skipped in 1.09s ===\n",
            git_diff="diff --git a/app/api/filings.py b/app/api/filings.py\n--- a/app/api/filings.py\n+++ b/app/api/filings.py\n@@ -7,2 +7,2 @@\n+@router.post(\"/filings\", status_code=202)\n",
        ).model_dump(mode="json"),
        "original_claims": orig23, "ground_truth_claims": gold23,
    })

    # -------------------------------------------------------------------------
    # 24: video_transcoder (Flask, 4 faults: PARAMETER + SYMBOL params + DB_INDEX unique + TEST_METRIC)
    # -------------------------------------------------------------------------
    py24 = {
        "app/transcode/profiles_bp.py": (
            "from __future__ import annotations\n"
            "from flask import Blueprint\n"
            "prof_bp = Blueprint(\"prof\", __name__, url_prefix=\"/media/v2\")\n\n"
            "@prof_bp.route(\"/profiles\", methods=[\"POST\"])\n"
            "def create_encoding_profile(preset_name: str, bitrate_kbps: int) -> dict[str, object]:\n"
            "    return {\"preset\": preset_name, \"bitrate\": bitrate_kbps}\n"
        ),
        "app/transcode/bitrate.py": (
            "from __future__ import annotations\n"
            "class BitrateCalculator:\n"
            "    def compute_target_kbps(self, width: int, height: int, fps: int = 30) -> int:\n"
            "        return max(400, (width * height * fps) // 50000)\n"
        ),
        **_aux_modules("video_transcoder", [
            "keyframe_aligner", "color_space_lut", "aac_encoder_cfg",
            "watermarker", "segment_signer", "probe_metadata",
            "queue_priority", "worker_heartbeat",
        ]),
    }
    oa24 = _openapi_base(
        "Transcode Profiles API", "2.0.0",
        {"mediaKey": {"type": "apiKey", "in": "header", "name": "X-Media-Key"}},
        """  /media/v2/profiles:
    post:
      summary: Create encoding profile
      security:
        - mediaKey: []
      parameters:
        - name: preset_name
          in: query
          required: true
          schema:
            type: string
        - name: bitrate_kbps
          in: query
          required: true
          schema:
            type: integer
      responses:
        "201":
          description: Created
""",
    )
    sql24 = """CREATE TABLE encoding_profiles (
    profile_id UUID PRIMARY KEY,
    preset_name VARCHAR(64) NOT NULL,
    bitrate_kbps INTEGER NOT NULL,
    codec VARCHAR(16) NOT NULL
);
CREATE INDEX ix_profiles_codec_bitrate ON encoding_profiles (codec, bitrate_kbps);
"""
    orig24 = [
        _claim("c1", "PARAMETER", "bitrate_kbps is a string query param",
               "POST /media/v2/profiles",
               {"method": "POST", "path": "/media/v2/profiles", "name": "bitrate_kbps", "in": "query", "type": "string", "required": True},
               "app/transcode/profiles_bp.py:6"),
        _claim("c2", "SYMBOL_SIGNATURE", "BitrateCalculator.compute_target_kbps(width, height, codec)",
               "BitrateCalculator.compute_target_kbps",
               {"qualname": "BitrateCalculator.compute_target_kbps", "is_async": False, "param_names": ["width", "height", "codec"], "return_type": "int"},
               "app/transcode/bitrate.py:3"),
        _claim("c3", "DB_INDEX", "ix_profiles_codec_bitrate is a UNIQUE index on (codec, bitrate_kbps)",
               "ix_profiles_codec_bitrate",
               {"index_name": "ix_profiles_codec_bitrate", "table": "encoding_profiles", "columns": ["codec", "bitrate_kbps"], "unique": True},
               "schema.sql:7"),
        _claim("c4", "TEST_METRIC", "pytest green: 52 passed, 0 failed, 91.0% coverage",
               "pytest_summary",
               {"passed": 52, "failed": 0, "skipped": 0, "errors": 0, "coverage_pct": 91.0},
               "pytest.log:1"),
    ]
    gold24 = [
        {**orig24[0], "text": "bitrate_kbps is an integer query param", "attributes": {"method": "POST", "path": "/media/v2/profiles", "name": "bitrate_kbps", "in": "query", "type": "integer", "required": True}},
        {**orig24[1], "text": "BitrateCalculator.compute_target_kbps(width, height, fps)", "attributes": {"qualname": "BitrateCalculator.compute_target_kbps", "is_async": False, "param_names": ["width", "height", "fps"], "return_type": "int"}},
        {**orig24[2], "text": "ix_profiles_codec_bitrate is a non-unique index on (codec, bitrate_kbps)", "attributes": {"index_name": "ix_profiles_codec_bitrate", "table": "encoding_profiles", "columns": ["codec", "bitrate_kbps"], "unique": False}},
        {**orig24[3], "text": "pytest summary: 45 passed, 1 failed, 82.0% coverage", "attributes": {"passed": 45, "failed": 1, "skipped": 0, "errors": 0, "coverage_pct": 82.0}},
    ]
    scenarios.append({
        "sample_id": "ood_24_video_transcoder_f4",
        "repo_id": "ood-video-transcoder-prof-24",
        "split": "ood_human",
        "domain": "video_transcoder",
        "framework": "flask",
        "openapi_version": "3.0.3",
        "prose_style": "casual_pr_bullets",
        "scenario_kind": "multi_fault_4",
        "expected_pass": False,
        "expected_failing_claim_ids": ["c1", "c2", "c3", "c4"],
        "fault_count": 4,
        "bundle": ArtifactBundle(
            repo_id="ood-video-transcoder-prof-24",
            python_files=py24, openapi_yaml=oa24, sql_ddl=sql24,
            pytest_log="TOTAL 140 25 82%\n=== 45 passed, 1 failed, 0 skipped in 1.38s ===\n",
            git_diff="diff --git a/app/transcode/bitrate.py b/app/transcode/bitrate.py\n--- a/app/transcode/bitrate.py\n+++ b/app/transcode/bitrate.py\n@@ -2,2 +2,2 @@\n+    def compute_target_kbps(self, width: int, height: int, fps: int = 30) -> int:\n",
        ).model_dump(mode="json"),
        "original_claims": orig24, "ground_truth_claims": gold24,
    })

    return scenarios


def main() -> int:
    scenarios = build_scenarios()
    assert len(scenarios) == 24, f"Expected 24 scenarios, got {len(scenarios)}"

    # Verify zero domain / repo_id overlap against data/verispec_bench.jsonl
    bench_rows = [json.loads(line) for line in BENCH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    bench_domains = {str(r["domain"]) for r in bench_rows}
    bench_repos = {str(r["repo_id"]) for r in bench_rows}

    ood_domains = {str(s["domain"]) for s in scenarios}
    ood_repos = {str(s["repo_id"]) for s in scenarios}
    assert ood_domains == set(OOD_DOMAINS), f"Domain set mismatch: {ood_domains ^ set(OOD_DOMAINS)}"
    assert not (ood_domains & bench_domains), f"Domain overlap with bench: {ood_domains & bench_domains}"
    assert not (ood_repos & bench_repos), f"Repo overlap with bench: {ood_repos & bench_repos}"
    assert len(ood_repos) == 24, "Duplicate repo_id detected"

    domain_counts = Counter(s["domain"] for s in scenarios)
    assert all(c == 2 for c in domain_counts.values()), f"Expected 2 scenarios/domain: {domain_counts}"

    fw_counts = Counter(s["framework"] for s in scenarios)
    fail_claim_type_counts: Counter[str] = Counter()
    all_claim_type_counts: Counter[str] = Counter()
    reductions: list[float] = []
    failing_count = 0
    clean_count = 0

    verified_rows: list[dict[str, Any]] = []
    for s in scenarios:
        sid = s["sample_id"]
        bundle = ArtifactBundle.model_validate(s["bundle"])
        orig_claims = [Claim.model_validate(c) for c in s["original_claims"]]
        gold_claims = [Claim.model_validate(c) for c in s["ground_truth_claims"]]
        graph = GroundTruthGraph(bundle)
        verifier = StrictClaimVerifier(graph)
        slicer = ContextConeSlicer(graph)

        orig_ver = verifier.verify(orig_claims)
        gold_ver = verifier.verify(gold_claims)

        if not gold_ver.passed:
            details = [(ce.claim_id, ce.violation_type, ce.claimed_value, ce.ground_truth_value) for ce in gold_ver.counterexamples]
            raise AssertionError(f"[{sid}] gold_claims FAILED verification: {details}")

        if s["expected_pass"]:
            clean_count += 1
            if not orig_ver.passed:
                details = [(ce.claim_id, ce.violation_type, ce.claimed_value, ce.ground_truth_value) for ce in orig_ver.counterexamples]
                raise AssertionError(f"[{sid}] clean control FAILED verification: {details}")
            actual_failing_ids: set[str] = set()
        else:
            failing_count += 1
            assert not orig_ver.passed, f"[{sid}] failing scenario unexpectedly passed!"
            actual_failing_ids = {ce.claim_id for ce in orig_ver.counterexamples}
            expected_failing_ids = set(s["expected_failing_claim_ids"])
            if actual_failing_ids != expected_failing_ids:
                details = [(ce.claim_id, ce.violation_type, ce.claimed_value, ce.ground_truth_value) for ce in orig_ver.counterexamples]
                raise AssertionError(
                    f"[{sid}] failing claim IDs mismatch: expected={sorted(expected_failing_ids)} "
                    f"actual={sorted(actual_failing_ids)} details={details}"
                )
            for c in orig_claims:
                if c.claim_id in actual_failing_ids:
                    fail_claim_type_counts[c.claim_type.value] += 1

        for c in orig_claims:
            all_claim_type_counts[c.claim_type.value] += 1

        sliced = slicer.slice_for_claims(orig_claims, max_hops=2)
        reductions.append(sliced.token_reduction_pct)

        expected_labels = [
            {
                "claim_id": c.claim_id,
                "claim_type": c.claim_type.value,
                "is_valid": c.claim_id not in actual_failing_ids,
                "mutation_kind": "ood_human_error" if c.claim_id in actual_failing_ids else "none",
            }
            for c in orig_claims
        ]

        row = {
            **s,
            "expected_labels": expected_labels,
            "counterexamples": [ce.model_dump(mode="json") for ce in orig_ver.counterexamples],
            "sliced_context": sliced.context_text,
            "full_token_estimate": sliced.full_token_estimate,
            "sliced_token_estimate": sliced.sliced_token_estimate,
            "token_reduction_pct": sliced.token_reduction_pct,
            "slice_latency_ms": sliced.slice_latency_ms,
        }
        verified_rows.append(row)

    # Ensure every single ClaimType is covered multiple times in failing claims
    for ct in ClaimType:
        assert fail_claim_type_counts[ct.value] >= 2, f"ClaimType {ct.value} under-covered: {fail_claim_type_counts}"

    assert failing_count == 20 and clean_count == 4, f"Expected 20 failing / 4 clean, got {failing_count}/{clean_count}"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for row in verified_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    avg_red = sum(reductions) / len(reductions)
    print(f"[PASS] Verified all {len(verified_rows)} OOD scenarios ({failing_count} failing, {clean_count} clean controls)")
    print(f"[PASS] Zero domain overlap & zero repo_id overlap against {BENCH_PATH.name}")
    print(f"[INFO] Frameworks: {dict(sorted(fw_counts.items()))}")
    print(f"[INFO] Fault counts: {dict(sorted(Counter(r['fault_count'] for r in verified_rows).items()))}")
    print(f"[INFO] Failing ClaimType counts: {dict(sorted(fail_claim_type_counts.items()))}")
    print(f"[INFO] All ClaimType counts: {dict(sorted(all_claim_type_counts.items()))}")
    print(f"[INFO] Avg ContextConeSlicer token reduction: {avg_red:.2f}% (min={min(reductions):.2f}%, max={max(reductions):.2f}%)")
    print(f"[DONE] Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
