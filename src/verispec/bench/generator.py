"""Complex, inclusive, deterministic 24-domain repo & claim generator with strict unseen-domain split."""

from __future__ import annotations

import gzip
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim, ClaimType
from verispec.verifier.engine import StrictClaimVerifier


@dataclass(frozen=True)
class DomainSpec:
    name: str
    entity_singular: str
    entity_plural: str
    id_param: str
    filter_param: str
    filter_type: str
    amount_col: str
    amount_sql_type: str
    status_col: str
    status_values: tuple[str, str]
    auth_guard: str
    alt_auth_guard: str
    oa_security: str
    alt_oa_security: str
    service_cls: str
    legacy_cls: str
    service_fn: str
    helper_fn: str
    create_status: int
    get_status: int
    route_prefix: str


# 18 Training Domains
TRAIN_DOMAIN_SPECS: tuple[DomainSpec, ...] = (
    DomainSpec("billing", "invoice", "invoices", "invoice_id", "currency", "str", "total_cents", "BIGINT", "ledger_state", ("pending", "settled"), "require_billing_scope", "require_admin_scope", "bearerAuth", "apiKeyAuth", "InvoiceService", "LegacyInvoiceService", "calculate_invoice_balance", "apply_tax_bracket", 201, 200, "/api/v2/billing"),
    DomainSpec("inventory", "sku_batch", "sku_batches", "batch_id", "warehouse_code", "str", "quantity_on_hand", "INTEGER", "stock_state", ("available", "quarantined"), "require_warehouse_role", "verify_api_key", "bearerAuth", "apiKeyAuth", "InventoryService", "LegacyInventoryService", "reserve_batch_units", "compute_reorder_point", 201, 200, "/api/v2/inventory"),
    DomainSpec("healthcare", "encounter", "encounters", "encounter_id", "department_code", "str", "triage_score", "INTEGER", "visit_state", ("scheduled", "discharged"), "require_hipaa_claims", "require_staff_badge", "oauth2", "apiKeyAuth", "EncounterService", "LegacyEncounterService", "evaluate_triage_priority", "mask_patient_identifier", 201, 200, "/api/v2/clinical"),
    DomainSpec("logistics", "shipment", "shipments", "shipment_id", "carrier_code", "str", "weight_grams", "BIGINT", "transit_state", ("manifested", "delivered"), "require_dispatch_scope", "require_driver_token", "bearerAuth", "oauth2", "ShipmentService", "LegacyShipmentService", "estimate_route_eta", "validate_customs_code", 202, 200, "/api/v2/logistics"),
    DomainSpec("iam", "role_binding", "role_bindings", "binding_id", "tenant_slug", "str", "ttl_seconds", "INTEGER", "grant_state", ("active", "revoked"), "require_super_admin", "require_mfa_session", "oauth2", "bearerAuth", "PolicyService", "LegacyPolicyService", "evaluate_policy_binding", "normalize_scope_list", 201, 200, "/api/v2/iam"),
    DomainSpec("analytics", "metric_job", "metric_jobs", "job_id", "window_days", "int", "row_count", "BIGINT", "run_state", ("queued", "completed"), "require_analyst_role", "require_ingest_key", "apiKeyAuth", "bearerAuth", "AnalyticsService", "LegacyAnalyticsService", "aggregate_window_metrics", "compute_percentile_bucket", 202, 200, "/api/v2/analytics"),
    DomainSpec("deployments", "release", "releases", "release_id", "cluster_name", "str", "replica_count", "INTEGER", "rollout_state", ("canary", "promoted"), "require_sre_approval", "require_ci_oidc", "bearerAuth", "apiKeyAuth", "ReleaseService", "LegacyReleaseService", "compute_canary_weight", "verify_image_digest", 202, 200, "/api/v2/deployments"),
    DomainSpec("notifications", "dispatch_rule", "dispatch_rules", "rule_id", "channel_type", "str", "retry_limit", "INTEGER", "delivery_state", ("enabled", "paused"), "require_notifier_scope", "require_webhook_hmac", "apiKeyAuth", "oauth2", "NotificationService", "LegacyNotificationService", "resolve_target_channels", "throttle_sender_quota", 201, 200, "/api/v2/notifications"),
    DomainSpec("payments", "payout", "payouts", "payout_id", "rail_code", "str", "amount_minor", "BIGINT", "settlement_state", ("initiated", "cleared"), "require_treasury_role", "require_audit_token", "bearerAuth", "apiKeyAuth", "PayoutService", "LegacyPayoutService", "reconcile_payout_ledger", "compute_fx_spread", 201, 200, "/api/v2/payments"),
    DomainSpec("fraud", "risk_case", "risk_cases", "case_id", "rule_family", "str", "risk_score", "INTEGER", "review_state", ("flagged", "cleared"), "require_risk_analyst", "require_ml_service", "oauth2", "apiKeyAuth", "RiskService", "LegacyRiskService", "score_transaction_risk", "aggregate_velocity_signals", 201, 200, "/api/v2/fraud"),
    DomainSpec("procurement", "purchase_order", "purchase_orders", "po_id", "vendor_code", "str", "line_total_cents", "BIGINT", "approval_state", ("draft", "approved"), "require_buyer_scope", "require_finance_lead", "bearerAuth", "oauth2", "ProcurementService", "LegacyProcurementService", "validate_budget_envelope", "match_vendor_terms", 201, 200, "/api/v2/procurement"),
    DomainSpec("subscriptions", "plan_grant", "plan_grants", "grant_id", "billing_cycle", "str", "seat_quota", "INTEGER", "sub_state", ("trialing", "active"), "require_account_admin", "require_portal_token", "bearerAuth", "apiKeyAuth", "SubscriptionService", "LegacySubscriptionService", "prorate_plan_upgrade", "resolve_entitlement_flags", 201, 200, "/api/v2/subscriptions"),
    DomainSpec("ticketing", "support_case", "support_cases", "ticket_id", "queue_slug", "str", "sla_minutes", "INTEGER", "ticket_state", ("open", "resolved"), "require_agent_scope", "require_customer_jwt", "bearerAuth", "oauth2", "TicketingService", "LegacyTicketingService", "assign_escalation_tier", "compute_sla_deadline", 201, 200, "/api/v2/support"),
    DomainSpec("catalog", "product_sku", "product_skus", "sku_id", "category_slug", "str", "unit_price_cents", "BIGINT", "publish_state", ("staged", "published"), "require_merchandiser", "require_cdn_signer", "apiKeyAuth", "bearerAuth", "CatalogService", "LegacyCatalogService", "build_variant_matrix", "sanitize_catalog_slug", 201, 200, "/api/v2/catalog"),
    DomainSpec("search", "index_shard", "index_shards", "shard_id", "locale_code", "str", "doc_count", "BIGINT", "shard_state", ("warming", "serving"), "require_search_admin", "require_query_key", "apiKeyAuth", "oauth2", "SearchService", "LegacySearchService", "plan_shard_rebalance", "normalize_analyzer_terms", 202, 200, "/api/v2/search"),
    DomainSpec("messaging", "topic_route", "topic_routes", "route_id", "partition_key", "str", "retention_hours", "INTEGER", "route_state", ("active", "draining"), "require_broker_ops", "require_producer_key", "bearerAuth", "apiKeyAuth", "MessagingService", "LegacyMessagingService", "compute_partition_offset", "validate_schema_subject", 201, 200, "/api/v2/messaging"),
    DomainSpec("telephony", "call_session", "call_sessions", "session_id", "trunk_code", "str", "duration_ms", "BIGINT", "call_state", ("ringing", "completed"), "require_voice_scope", "require_sip_gateway", "bearerAuth", "oauth2", "TelephonyService", "LegacyTelephonyService", "calculate_call_tariff", "mask_caller_number", 201, 200, "/api/v2/telephony"),
    DomainSpec("compliance", "attestation", "attestations", "attestation_id", "framework_code", "str", "control_count", "INTEGER", "audit_state", ("pending", "certified"), "require_compliance_officer", "require_external_auditor", "oauth2", "bearerAuth", "ComplianceService", "LegacyComplianceService", "evaluate_control_coverage", "hash_evidence_bundle", 201, 200, "/api/v2/compliance"),
)

# 6 Strictly Unseen Held-Out Benchmark Domains (0 overlap with train!)
BENCH_DOMAIN_SPECS: tuple[DomainSpec, ...] = (
    DomainSpec("underwriting", "policy_quote", "policy_quotes", "quote_id", "coverage_tier", "str", "premium_cents", "BIGINT", "quote_state", ("quoted", "bound"), "require_underwriter", "require_broker_jwt", "bearerAuth", "oauth2", "UnderwritingService", "LegacyUnderwritingService", "compute_risk_premium", "normalize_actuarial_table", 201, 200, "/api/v2/underwriting"),
    DomainSpec("genomics", "sequencing_run", "sequencing_runs", "run_id", "assay_panel", "str", "read_depth", "INTEGER", "pipeline_state", ("aligning", "qc_passed"), "require_lab_director", "require_sequencer_key", "oauth2", "apiKeyAuth", "GenomicsService", "LegacyGenomicsService", "evaluate_coverage_metrics", "validate_fastq_checksum", 202, 200, "/api/v2/genomics"),
    DomainSpec("grid_energy", "meter_reading", "meter_readings", "reading_id", "substation_code", "str", "watt_hours", "BIGINT", "grid_state", ("ingested", "validated"), "require_grid_operator", "require_meter_cert", "apiKeyAuth", "bearerAuth", "GridEnergyService", "LegacyGridEnergyService", "detect_load_anomaly", "convert_tariff_window", 201, 200, "/api/v2/energy"),
    DomainSpec("fleet_iot", "vehicle_beacon", "vehicle_beacons", "beacon_id", "depot_code", "str", "odometer_meters", "BIGINT", "fleet_state", ("enroute", "parked"), "require_fleet_admin", "require_device_mtls", "bearerAuth", "apiKeyAuth", "FleetService", "LegacyFleetService", "forecast_maintenance_window", "filter_gps_jitter", 202, 200, "/api/v2/fleet"),
    DomainSpec("customs", "manifest_entry", "manifest_entries", "entry_id", "port_code", "str", "declared_value_cents", "BIGINT", "clearance_state", ("held", "released"), "require_customs_broker", "require_port_token", "oauth2", "bearerAuth", "CustomsService", "LegacyCustomsService", "calculate_duty_assessment", "validate_hs_tariff_code", 201, 200, "/api/v2/customs"),
    DomainSpec("media_drm", "license_grant", "license_grants", "license_id", "codec_profile", "str", "max_devices", "INTEGER", "drm_state", ("issued", "expired"), "require_drm_signer", "require_player_token", "bearerAuth", "oauth2", "DrmService", "LegacyDrmService", "issue_widevine_policy", "verify_watermark_seed", 201, 200, "/api/v2/drm"),
)

DOMAIN_SPECS: tuple[DomainSpec, ...] = TRAIN_DOMAIN_SPECS + BENCH_DOMAIN_SPECS

_ALL_CLAIM_TYPES: tuple[ClaimType, ...] = tuple(ClaimType)
_TYPE_TO_PY = {"str": "str", "int": "int", "bool": "bool", "float": "float"}
_TYPE_TO_OA = {"str": "string", "int": "integer", "bool": "boolean", "float": "number"}
_ALT_PY_TYPE = {"str": "int", "int": "uuid", "bool": "str", "float": "int"}
_ALT_SQL_TYPE = {
    "INTEGER": "VARCHAR(64)",
    "BIGINT": "JSONB",
    "VARCHAR(64)": "INTEGER",
    "JSONB": "BOOLEAN",
    "TIMESTAMPTZ": "TEXT",
    "UUID": "BIGINT",
}

_NOISE_MODULE_POOL: tuple[str, ...] = (
    "telemetry_sink",
    "cache_warmer",
    "retention_cleanup",
    "csv_exporter",
    "legacy_gateway",
    "banner_formatter",
    "clock_skew_guard",
    "retry_backoff",
    "trace_redactor",
    "quota_snapshot",
    "mime_sniffer",
)

_PROSE_STYLES: tuple[str, ...] = (
    "github_pr",
    "architecture_rfc",
    "release_changelog",
    "breaking_change_advisory",
    "security_audit",
    "llm_auto_summary",
)


def _format_prose(style: str, core: str, target: str) -> str:
    if style == "github_pr":
        return f"[PR Summary] `{target}` — {core}."
    if style == "architecture_rfc":
        return f"RFC §4.2: Service contract for `{target}` guarantees that {core}."
    if style == "release_changelog":
        return f"* Changed `{target}`: {core}."
    if style == "breaking_change_advisory":
        return f"ADVISORY (Breaking Change) on `{target}`: callers must note that {core}."
    if style == "security_audit":
        return f"Audit Response [{target}]: verified implementation confirms {core}."
    return f"Auto-Summary: Updated `{target}` so that {core}."


def _noise_module(module_name: str, repo_id: str, idx: int) -> str:
    fn = f"{module_name}_{idx}"
    return (
        f'"""Auxiliary {module_name} utility ({repo_id})."""\n'
        f"from __future__ import annotations\n"
        f"def run_{fn}(key: str, retries: int = {2 + (idx % 4)}) -> dict[str, object]:\n"
        f'    return {{"mod": "{fn}", "key": key.strip().lower(), "retries": retries}}\n'
        f"def avg_{fn}(vals: list[float]) -> float:\n"
        f"    return round(sum(vals) / len(vals), 3) if vals else 0.0\n"
        f"def fmt_{fn}(label: str) -> str:\n"
        f'    return f"[{module_name}] {{label.strip()}}"\n'
    )


def _build_bundle(
    spec: DomainSpec,
    repo_id: str,
    split: str,
    rng: random.Random,
) -> tuple[ArtifactBundle, dict[str, Any]]:
    """Build a 12–16 Python-file repo with v1/v2 routers, legacy/active service classes, and shadow tables."""
    framework = rng.choice(["fastapi", "flask"])
    oa_version = rng.choice(["3.0.3", "3.1.0"])
    suffix = f"_{rng.randint(10, 99)}" if split == "train" else f"_u{rng.randint(10, 99)}"
    table_name = f"{spec.entity_plural}{suffix}"
    archive_table = f"{spec.entity_plural}{suffix}_archive"
    secondary_table = f"{spec.name}_events{suffix}"
    idx_unique_name = f"uq_{spec.entity_plural}_ref{suffix}"
    idx_comp_name = f"ix_{spec.entity_plural}_lookup{suffix}"
    route_base = f"{spec.route_prefix}/{spec.entity_plural}"
    v1_prefix = spec.route_prefix.replace("/v2/", "/v1/")
    v1_route_base = f"{v1_prefix}/{spec.entity_plural}"
    route_item = f"{route_base}/{{{spec.id_param}}}"
    create_path = route_base
    get_path = route_item
    list_path = route_base
    filter_py_type = _TYPE_TO_PY[spec.filter_type]
    filter_oa_type = _TYPE_TO_OA[spec.filter_type]
    is_async_service = rng.choice([True, False])
    service_return_type = "dict[str, object]" if rng.choice([True, False]) else "int"
    alt_return_type = "str" if service_return_type == "int" else "list[str]"
    svc_kw = "async def" if is_async_service else "def"

    passed_count = rng.randint(28, 190)
    failed_count = rng.randint(1, 5)
    skipped_count = rng.randint(1, 8)
    errors_count = 0
    coverage_pct = float(rng.randint(68, 91))

    if framework == "fastapi":
        auth_claim_guard = spec.auth_guard
        alt_auth_claim_guard = spec.alt_auth_guard
        router_v2_src = (
            f'"""Active FastAPI v2 router for {spec.name} ({repo_id})."""\n'
            f"from __future__ import annotations\n"
            f"from fastapi import APIRouter, Depends, Query\n"
            f'router = APIRouter(prefix="{spec.route_prefix}", tags=["{spec.name}-v2"])\n'
            f"def {spec.auth_guard}() -> str:\n"
            f'    return "verified"\n'
            f'@router.get("/{spec.entity_plural}/{{{spec.id_param}}}", status_code={spec.get_status})\n'
            f"async def get_{spec.entity_singular}(\n"
            f"    {spec.id_param}: str,\n"
            f"    {spec.filter_param}: {filter_py_type},\n"
            f"    actor: str = Depends({spec.auth_guard}),\n"
            f") -> dict[str, object]:\n"
            f'    return {{"{spec.id_param}": {spec.id_param}, "{spec.filter_param}": {spec.filter_param}, "actor": actor}}\n'
            f'@router.post("/{spec.entity_plural}", status_code={spec.create_status})\n'
            f"async def create_{spec.entity_singular}(\n"
            f"    external_ref: str,\n"
            f"    {spec.amount_col}: int,\n"
            f"    actor: str = Depends({spec.auth_guard}),\n"
            f") -> dict[str, object]:\n"
            f'    return {{"external_ref": external_ref, "{spec.amount_col}": {spec.amount_col}, "actor": actor}}\n'
            f'@router.get("/{spec.entity_plural}", status_code=200)\n'
            f"async def list_{spec.entity_plural}(limit: int = Query(default=25)) -> list[dict[str, object]]:\n"
            f'    return [{{"limit": limit}}]\n'
        )
        router_v1_decoy = (
            f'"""Deprecated v1 decoy router for {spec.name} ({repo_id})."""\n'
            f"from __future__ import annotations\n"
            f"from fastapi import APIRouter\n"
            f'v1_router = APIRouter(prefix="{v1_prefix}", tags=["{spec.name}-v1"])\n'
            f'@v1_router.get("/{spec.entity_plural}", status_code=200)\n'
            f"def legacy_list_{spec.entity_plural}(page: int = 1) -> list[dict[str, object]]:\n"
            f'    return [{{"page": page}}]\n'
        )
    else:
        auth_claim_guard = spec.oa_security
        alt_auth_claim_guard = spec.alt_oa_security
        router_v2_src = (
            f'"""Active Flask v2 blueprint for {spec.name} ({repo_id})."""\n'
            f"from __future__ import annotations\n"
            f"from flask import Blueprint\n"
            f'bp = Blueprint("{spec.name}_v2", __name__, url_prefix="{spec.route_prefix}")\n'
            f'@bp.route("/{spec.entity_plural}/{{{spec.id_param}}}", methods=["GET"])\n'
            f"def get_{spec.entity_singular}({spec.id_param}: str, {spec.filter_param}: {filter_py_type}) -> dict[str, object]:\n"
            f'    return {{"{spec.id_param}": {spec.id_param}, "{spec.filter_param}": {spec.filter_param}}}\n'
            f'@bp.route("/{spec.entity_plural}", methods=["POST"])\n'
            f"def create_{spec.entity_singular}(external_ref: str, {spec.amount_col}: int) -> dict[str, object]:\n"
            f'    return {{"external_ref": external_ref, "{spec.amount_col}": {spec.amount_col}}}\n'
            f'@bp.route("/{spec.entity_plural}", methods=["GET"])\n'
            f"def list_{spec.entity_plural}(limit: int = 25) -> list[dict[str, object]]:\n"
            f'    return [{{"limit": limit}}]\n'
        )
        router_v1_decoy = (
            f'"""Deprecated Flask v1 decoy blueprint for {spec.name} ({repo_id})."""\n'
            f"from __future__ import annotations\n"
            f"from flask import Blueprint\n"
            f'bp_v1 = Blueprint("{spec.name}_v1", __name__, url_prefix="{v1_prefix}")\n'
            f'@bp_v1.route("/{spec.entity_plural}", methods=["GET"])\n'
            f"def legacy_list_{spec.entity_plural}(page: int = 1) -> list[dict[str, object]]:\n"
            f'    return [{{"page": page}}]\n'
        )

    active_service_src = (
        f'"""Active service class for {spec.name} ({repo_id})."""\n'
        f"from __future__ import annotations\n"
        f"class {spec.service_cls}:\n"
        f"    {svc_kw} {spec.service_fn}(\n"
        f"        self,\n"
        f"        {spec.id_param}: str,\n"
        f"        {spec.amount_col}: int,\n"
        f"        include_archived: bool = False,\n"
        f"    ) -> {service_return_type}:\n"
        f'        """Compute state over active table {table_name}."""\n'
        f"        base = max(0, int({spec.amount_col}))\n"
        f"        if include_archived:\n"
        f"            base += 1\n"
        f'        {"return base" if service_return_type == "int" else f"return {{\x27id\x27: {spec.id_param}, \x27value\x27: base, \x27table\x27: \x27{table_name}\x27}}"}\n'
        f"    def {spec.helper_fn}(self, raw_value: str) -> str:\n"
        f"        return raw_value.strip().lower()\n"
    )

    legacy_service_decoy = (
        f'"""Deprecated decoy service class for {spec.name} ({repo_id})."""\n'
        f"from __future__ import annotations\n"
        f"class {spec.legacy_cls}:\n"
        f"    def compute_legacy_total(self, {spec.amount_col}: int) -> int:\n"
        f"        return max(0, {spec.amount_col})\n"
    )

    models_src = (
        f'"""Domain model for {spec.name} ({repo_id})."""\n'
        f"from __future__ import annotations\n"
        f"from dataclasses import dataclass\n"
        f"@dataclass(frozen=True)\n"
        f'class {spec.entity_singular.title().replace("_", "")}Record:\n'
        f"    {spec.id_param}: str\n"
        f"    external_ref: str\n"
        f"    {spec.amount_col}: int\n"
        f'    {spec.status_col}: str = "{spec.status_values[0]}"\n'
    )

    # 5 core/decoy files + 7..11 noise files = 12..16 Python files per repo
    python_files: dict[str, str] = {
        f"app/routers/{spec.name}_v2_router.py": router_v2_src,
        f"app/routers/{spec.name}_v1_decoy.py": router_v1_decoy,
        f"app/services/{spec.name}_service.py": active_service_src,
        f"app/services/{spec.name}_legacy_service.py": legacy_service_decoy,
        f"app/models/{spec.name}_models.py": models_src,
    }
    num_noise = rng.randint(7, 11)
    chosen_noise = rng.sample(_NOISE_MODULE_POOL, k=num_noise)
    for idx, mod in enumerate(chosen_noise, start=1):
        folder = "workers" if idx % 2 == 0 else "utils"
        python_files[f"app/{folder}/{mod}.py"] = _noise_module(mod, repo_id, idx)

    openapi_yaml = (
        f'openapi: "{oa_version}"\n'
        f"info:\n"
        f'  title: "{spec.name.title()} Service API"\n'
        f'  version: "2.0.0"\n'
        f"components:\n"
        f"  securitySchemes:\n"
        f"    bearerAuth:\n"
        f"      type: http\n"
        f"      scheme: bearer\n"
        f"    apiKeyAuth:\n"
        f"      type: apiKey\n"
        f"      in: header\n"
        f"      name: X-API-Key\n"
        f"    oauth2:\n"
        f"      type: oauth2\n"
        f"paths:\n"
        f"  {get_path}:\n"
        f"    get:\n"
        f"      summary: Get {spec.entity_singular}\n"
        f"      security:\n"
        f"        - {spec.oa_security}: []\n"
        f"      parameters:\n"
        f"        - name: {spec.id_param}\n"
        f"          in: path\n"
        f"          required: true\n"
        f"          schema:\n"
        f"            type: string\n"
        f"        - name: {spec.filter_param}\n"
        f"          in: query\n"
        f"          required: true\n"
        f"          schema:\n"
        f"            type: {filter_oa_type}\n"
        f"      responses:\n"
        f'        "{spec.get_status}":\n'
        f"          description: OK\n"
        f"  {create_path}:\n"
        f"    post:\n"
        f"      summary: Create {spec.entity_singular}\n"
        f"      security:\n"
        f"        - {spec.oa_security}: []\n"
        f"      parameters:\n"
        f"        - name: external_ref\n"
        f"          in: query\n"
        f"          required: true\n"
        f"          schema:\n"
        f"            type: string\n"
        f"        - name: {spec.amount_col}\n"
        f"          in: query\n"
        f"          required: true\n"
        f"          schema:\n"
        f"            type: integer\n"
        f"      responses:\n"
        f'        "{spec.create_status}":\n'
        f"          description: Created\n"
        f"    get:\n"
        f"      summary: List {spec.entity_plural}\n"
        f"      parameters:\n"
        f"        - name: limit\n"
        f"          in: query\n"
        f"          required: false\n"
        f"          schema:\n"
        f"            type: integer\n"
        f"      responses:\n"
        f'        "200":\n'
        f"          description: OK\n"
        f"  {v1_route_base}:\n"
        f"    get:\n"
        f"      summary: Deprecated v1 list\n"
        f"      responses:\n"
        f'        "200":\n'
        f"          description: OK\n"
        f"  /internal/healthz:\n"
        f"    get:\n"
        f"      summary: Public health probe\n"
        f"      responses:\n"
        f'        "200":\n'
        f"          description: OK\n"
    )

    sql_ddl = (
        f"CREATE TABLE {table_name} (\n"
        f"    id UUID PRIMARY KEY,\n"
        f"    external_ref VARCHAR(64) NOT NULL UNIQUE,\n"
        f"    {spec.amount_col} {spec.amount_sql_type} NOT NULL,\n"
        f"    {spec.status_col} VARCHAR(32) NOT NULL,\n"
        f"    metadata_json JSONB,\n"
        f"    tenant_id UUID NOT NULL,\n"
        f"    created_at TIMESTAMPTZ NOT NULL\n"
        f");\n\n"
        f"CREATE TABLE {archive_table} (\n"
        f"    id UUID PRIMARY KEY,\n"
        f"    external_ref VARCHAR(64) NOT NULL,\n"
        f"    archived_at TIMESTAMPTZ NOT NULL\n"
        f");\n\n"
        f"CREATE TABLE {secondary_table} (\n"
        f"    event_id UUID PRIMARY KEY,\n"
        f"    entity_id UUID NOT NULL,\n"
        f"    actor_id UUID NOT NULL,\n"
        f"    payload JSONB NOT NULL,\n"
        f"    recorded_at TIMESTAMPTZ NOT NULL,\n"
        f"    FOREIGN KEY (entity_id) REFERENCES {table_name}(id)\n"
        f");\n\n"
        f"CREATE TABLE ops_heartbeat_nodes (\n"
        f"    node_id UUID PRIMARY KEY,\n"
        f"    region VARCHAR(32) NOT NULL,\n"
        f"    last_seen_epoch BIGINT NOT NULL\n"
        f");\n\n"
        f"CREATE UNIQUE INDEX {idx_unique_name} ON {table_name} (external_ref);\n"
        f"CREATE INDEX {idx_comp_name} ON {table_name} (tenant_id, {spec.status_col});\n"
        f"CREATE INDEX ix_ops_heartbeat_region ON ops_heartbeat_nodes (region, last_seen_epoch);\n"
    )

    pytest_log = (
        f"TOTAL  140  18  {int(coverage_pct)}%\n"
        f"=== {passed_count} passed, {failed_count} failed, {skipped_count} skipped in 1.44s ===\n"
    )

    git_diff = (
        f"diff --git a/app/services/{spec.name}_service.py b/app/services/{spec.name}_service.py\n"
        f"--- a/app/services/{spec.name}_service.py\n"
        f"+++ b/app/services/{spec.name}_service.py\n"
        f"@@ -1,4 +1,5 @@\n"
        f" class {spec.service_cls}:\n"
        f"+    # tightened invariant for {repo_id}\n"
    )

    bundle = ArtifactBundle(
        repo_id=repo_id,
        python_files=python_files,
        openapi_yaml=openapi_yaml,
        sql_ddl=sql_ddl,
        pytest_log=pytest_log,
        git_diff=git_diff,
    )

    meta: dict[str, Any] = {
        "spec": spec,
        "framework": framework,
        "oa_version": oa_version,
        "table_name": table_name,
        "archive_table": archive_table,
        "idx_comp_name": idx_comp_name,
        "get_path": get_path,
        "create_path": create_path,
        "v1_route_base": v1_route_base,
        "filter_py_type": filter_py_type,
        "is_async_service": is_async_service,
        "service_return_type": service_return_type,
        "alt_return_type": alt_return_type,
        "auth_claim_guard": auth_claim_guard,
        "alt_auth_claim_guard": alt_auth_claim_guard,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "skipped_count": skipped_count,
        "errors_count": errors_count,
        "coverage_pct": coverage_pct,
    }
    return bundle, meta


def _build_valid_claim(claim_id: str, claim_type: ClaimType, meta: dict[str, Any], style: str) -> Claim:
    spec: DomainSpec = meta["spec"]
    if claim_type == ClaimType.ENDPOINT:
        target = f"POST {meta['create_path']}"
        return Claim(
            claim_id=claim_id,
            claim_type=claim_type,
            target=target,
            text=_format_prose(style, f"creates a {spec.entity_singular} via create_{spec.entity_singular}", target),
            attributes={"method": "POST", "path": meta["create_path"], "handler": f"create_{spec.entity_singular}"},
            source_span=f"app/routers/{spec.name}_v2_router.py:12",
        )
    if claim_type == ClaimType.PARAMETER:
        target = f"GET {meta['get_path']}"
        return Claim(
            claim_id=claim_id,
            claim_type=claim_type,
            target=target,
            text=_format_prose(style, f"query parameter {spec.filter_param} is required ({meta['filter_py_type']})", target),
            attributes={
                "method": "GET",
                "path": meta["get_path"],
                "name": spec.filter_param,
                "in": "query",
                "type": meta["filter_py_type"],
                "required": True,
            },
            source_span=f"app/routers/{spec.name}_v2_router.py:6",
        )
    if claim_type == ClaimType.RESPONSE_STATUS:
        target = f"POST {meta['create_path']}"
        return Claim(
            claim_id=claim_id,
            claim_type=claim_type,
            target=target,
            text=_format_prose(style, f"successful requests return HTTP {spec.create_status}", target),
            attributes={"method": "POST", "path": meta["create_path"], "status_code": spec.create_status},
            source_span=f"app/routers/{spec.name}_v2_router.py:11",
        )
    if claim_type == ClaimType.SYMBOL_SIGNATURE:
        target = f"{spec.service_cls}.{spec.service_fn}"
        params = [spec.id_param, spec.amount_col, "include_archived"]
        return Claim(
            claim_id=claim_id,
            claim_type=claim_type,
            target=target,
            text=_format_prose(style, f"signature is ({', '.join(params)}) -> {meta['service_return_type']} (is_async={meta['is_async_service']})", target),
            attributes={
                "qualname": target,
                "is_async": meta["is_async_service"],
                "param_names": params,
                "return_type": meta["service_return_type"],
            },
            source_span=f"app/services/{spec.name}_service.py:4",
        )
    if claim_type == ClaimType.DB_SCHEMA:
        table = meta["table_name"]
        col = spec.amount_col
        target = f"{table}.{col}"
        return Claim(
            claim_id=claim_id,
            claim_type=claim_type,
            target=target,
            text=_format_prose(style, f"column type is {spec.amount_sql_type} NOT NULL", target),
            attributes={"table": table, "column": col, "type": spec.amount_sql_type, "not_null": True},
            source_span="schema.sql:4",
        )
    if claim_type == ClaimType.DB_INDEX:
        idx_name = meta["idx_comp_name"]
        cols = ["tenant_id", spec.status_col]
        return Claim(
            claim_id=claim_id,
            claim_type=claim_type,
            target=idx_name,
            text=_format_prose(style, f"non-unique composite index on {meta['table_name']}({', '.join(cols)})", idx_name),
            attributes={"index_name": idx_name, "table": meta["table_name"], "columns": cols, "unique": False},
            source_span="schema.sql:32",
        )
    if claim_type == ClaimType.TEST_METRIC:
        return Claim(
            claim_id=claim_id,
            claim_type=claim_type,
            target="pytest_summary",
            text=_format_prose(
                style,
                f"suite reports {meta['passed_count']} passed, {meta['failed_count']} failed, {meta['skipped_count']} skipped, coverage {meta['coverage_pct']:.1f}%",
                "pytest_summary",
            ),
            attributes={
                "passed": meta["passed_count"],
                "failed": meta["failed_count"],
                "skipped": meta["skipped_count"],
                "errors": meta["errors_count"],
                "coverage_pct": meta["coverage_pct"],
            },
            source_span="pytest.log:1",
        )
    target = f"GET {meta['get_path']}"
    guard = meta["auth_claim_guard"]
    return Claim(
        claim_id=claim_id,
        claim_type=claim_type,
        target=target,
        text=_format_prose(style, f"requests require auth guard {guard}", target),
        attributes={"method": "GET", "path": meta["get_path"], "auth_guard": guard},
        source_span=f"app/routers/{spec.name}_v2_router.py:7",
    )


def _mutate_claim(valid: Claim, meta: dict[str, Any], rng: random.Random, style: str) -> tuple[Claim, str]:
    spec: DomainSpec = meta["spec"]
    attrs = dict(valid.attributes)
    ct = valid.claim_type

    if ct == ClaimType.ENDPOINT:
        mode = rng.choice(["verb_swap", "prefix_drift", "phantom"])
        if mode == "verb_swap":
            bad_method = rng.choice(["PUT", "PATCH"])
            attrs["method"] = bad_method
            new_target = f"{bad_method} {meta['create_path']}"
            return valid.model_copy(update={"target": new_target, "text": _format_prose(style, f"creates a record via {bad_method}", new_target), "attributes": attrs}), "WRONG_HTTP_METHOD"
        if mode == "prefix_drift":
            v1_path = meta["create_path"].replace("/v2/", "/v1/")
            attrs["path"] = v1_path
            new_target = f"POST {v1_path}"
            return valid.model_copy(update={"target": new_target, "text": _format_prose(style, "creates a record on v1 prefix", new_target), "attributes": attrs}), "ENDPOINT_NOT_FOUND"
        phantom = f"{meta['create_path']}/bulk_sync"
        attrs["path"] = phantom
        new_target = f"POST {phantom}"
        return valid.model_copy(update={"target": new_target, "text": _format_prose(style, "performs bulk synchronization", new_target), "attributes": attrs}), "ENDPOINT_NOT_FOUND"

    if ct == ClaimType.PARAMETER:
        mode = rng.choice(["required", "type", "location", "phantom"])
        if mode == "required":
            attrs["required"] = False
            return valid.model_copy(update={"text": _format_prose(style, f"parameter {spec.filter_param} is optional", valid.target), "attributes": attrs}), "PARAMETER_REQUIRED_MISMATCH"
        if mode == "type":
            bad_type = _ALT_PY_TYPE[meta["filter_py_type"]]
            attrs["type"] = bad_type
            return valid.model_copy(update={"text": _format_prose(style, f"parameter {spec.filter_param} expects {bad_type}", valid.target), "attributes": attrs}), "PARAMETER_TYPE_MISMATCH"
        if mode == "location":
            attrs["in"] = rng.choice(["header", "path"])
            return valid.model_copy(update={"text": _format_prose(style, f"parameter {spec.filter_param} is in {attrs['in']}", valid.target), "attributes": attrs}), "PARAMETER_LOCATION_MISMATCH"
        bad_name = "include_deleted"
        attrs["name"] = bad_name
        attrs["required"] = False
        return valid.model_copy(update={"text": _format_prose(style, f"supports optional flag {bad_name}", valid.target), "attributes": attrs}), "PARAMETER_NOT_FOUND"

    if ct == ClaimType.RESPONSE_STATUS:
        candidates = [c for c in (200, 201, 202, 204, 409, 422, 429) if c != spec.create_status]
        bad_code = rng.choice(candidates)
        attrs["status_code"] = bad_code
        return valid.model_copy(update={"text": _format_prose(style, f"returns HTTP {bad_code}", valid.target), "attributes": attrs}), "STATUS_CODE_MISMATCH"

    if ct == ClaimType.SYMBOL_SIGNATURE:
        mode = rng.choice(["async", "return_type", "params", "wrong_owner"])
        if mode == "async":
            attrs["is_async"] = not bool(meta["is_async_service"])
            return valid.model_copy(update={"text": _format_prose(style, f"is_async={attrs['is_async']}", valid.target), "attributes": attrs}), "SYMBOL_ASYNC_MISMATCH"
        if mode == "return_type":
            attrs["return_type"] = meta["alt_return_type"]
            return valid.model_copy(update={"text": _format_prose(style, f"returns {attrs['return_type']}", valid.target), "attributes": attrs}), "SYMBOL_RETURN_TYPE_MISMATCH"
        if mode == "params":
            attrs["param_names"] = [spec.amount_col, spec.id_param, "include_archived"]
            return valid.model_copy(update={"text": _format_prose(style, "accepts parameters in swapped order", valid.target), "attributes": attrs}), "SYMBOL_PARAMS_MISMATCH"
        wrong_owner = f"{spec.legacy_cls}.{spec.service_fn}"
        attrs["qualname"] = wrong_owner
        return valid.model_copy(update={"target": wrong_owner, "text": _format_prose(style, "owned by legacy service class", wrong_owner), "attributes": attrs}), "SYMBOL_NOT_FOUND"

    if ct == ClaimType.DB_SCHEMA:
        mode = rng.choice(["type", "not_null", "unique", "phantom_col"])
        if mode == "type":
            bad_sql = _ALT_SQL_TYPE.get(spec.amount_sql_type, "TEXT")
            attrs["type"] = bad_sql
            return valid.model_copy(update={"text": _format_prose(style, f"column type is {bad_sql}", valid.target), "attributes": attrs}), "COLUMN_TYPE_MISMATCH"
        if mode == "not_null":
            attrs["not_null"] = False
            return valid.model_copy(update={"text": _format_prose(style, "column allows NULL values", valid.target), "attributes": attrs}), "CONSTRAINT_MISMATCH"
        if mode == "unique":
            attrs["unique"] = True
            return valid.model_copy(update={"text": _format_prose(style, "column enforces UNIQUE constraint", valid.target), "attributes": attrs}), "CONSTRAINT_MISMATCH"
        bad_col = f"{spec.amount_col}_legacy"
        attrs["column"] = bad_col
        new_target = f"{meta['table_name']}.{bad_col}"
        return valid.model_copy(update={"target": new_target, "text": _format_prose(style, "stores legacy numeric value", new_target), "attributes": attrs}), "COLUMN_NOT_FOUND"

    if ct == ClaimType.DB_INDEX:
        mode = rng.choice(["columns_order", "unique", "wrong_table"])
        if mode == "columns_order":
            attrs["columns"] = [spec.status_col, "tenant_id"]
            return valid.model_copy(update={"text": _format_prose(style, f"indexed column order is ({spec.status_col}, tenant_id)", valid.target), "attributes": attrs}), "INDEX_COLUMNS_MISMATCH"
        if mode == "unique":
            attrs["unique"] = True
            return valid.model_copy(update={"text": _format_prose(style, "index enforces UNIQUE constraint", valid.target), "attributes": attrs}), "INDEX_UNIQUE_MISMATCH"
        attrs["table"] = meta["archive_table"]
        return valid.model_copy(update={"text": _format_prose(style, f"index targets shadow table {meta['archive_table']}", valid.target), "attributes": attrs}), "INDEX_TABLE_MISMATCH"

    if ct == ClaimType.TEST_METRIC:
        mode = rng.choice(["inflate_passed", "hide_failed", "inflate_cov"])
        if mode == "inflate_passed":
            bad_passed = int(meta["passed_count"]) + int(meta["skipped_count"]) + int(meta["failed_count"])
            attrs["passed"] = bad_passed
            return valid.model_copy(update={"text": _format_prose(style, f"suite reports {bad_passed} passed", valid.target), "attributes": attrs}), "TEST_COUNT_MISMATCH"
        if mode == "hide_failed":
            attrs["failed"] = 0
            return valid.model_copy(update={"text": _format_prose(style, "suite reports 0 failures", valid.target), "attributes": attrs}), "TEST_COUNT_MISMATCH"
        bad_cov = min(99.0, float(meta["coverage_pct"]) + rng.randint(4, 9))
        attrs["coverage_pct"] = bad_cov
        return valid.model_copy(update={"text": _format_prose(style, f"coverage reached {bad_cov:.1f}%", valid.target), "attributes": attrs}), "COVERAGE_MISMATCH"

    # AUTH_GUARD
    mode = rng.choice(["wrong_scope", "public_claim"])
    if mode == "wrong_scope":
        alt_g = meta["alt_auth_claim_guard"]
        attrs["auth_guard"] = alt_g
        return valid.model_copy(update={"text": _format_prose(style, f"enforces {alt_g}", valid.target), "attributes": attrs}), "AUTH_GUARD_MISMATCH"
    attrs["auth_guard"] = "public"
    attrs["required"] = False
    return valid.model_copy(update={"text": _format_prose(style, "is publicly accessible without authentication", valid.target), "attributes": attrs}), "AUTH_GUARD_MISMATCH"


def generate_scenario(
    index: int,
    split: str,
    rng: random.Random,
    scenario_kind: str | None = None,
    primary_claim_type: ClaimType | None = None,
) -> dict[str, Any]:
    """Generate a single complex multi-claim scenario from the split's disjoint domain pool."""
    domain_pool = TRAIN_DOMAIN_SPECS if split == "train" else BENCH_DOMAIN_SPECS
    spec = domain_pool[index % len(domain_pool)]
    repo_id = f"{split}-{spec.name}-{index:05d}"
    sample_id = f"{split}_{index:05d}_{spec.name}"
    bundle, meta = _build_bundle(spec, repo_id=repo_id, split=split, rng=rng)
    style = _PROSE_STYLES[index % len(_PROSE_STYLES)]

    if primary_claim_type is None:
        primary_claim_type = _ALL_CLAIM_TYPES[(index // len(domain_pool) + index) % len(_ALL_CLAIM_TYPES)]

    # ~20% all-valid hard negative controls (4-6 claims)
    # ~30% single-fault high-stealth traps (1 subtle fault inside 4-6 claims)
    # ~50% multi-fault cross-layer PRs (5-8 claims: 2-4 simultaneous faults + 3-4 valid claims)
    if scenario_kind is None:
        roll = index % 20
        if roll < 4:
            scenario_kind = "clean_control"
        elif roll < 10:
            scenario_kind = "single_fault"
        else:
            scenario_kind = "multi_fault_pr"

    original_claims: list[Claim] = []
    gt_claims: list[Claim] = []
    expected_labels: list[dict[str, Any]] = []

    other_types = [ct for ct in _ALL_CLAIM_TYPES if ct != primary_claim_type]
    rng.shuffle(other_types)

    if scenario_kind == "clean_control":
        n_valid = rng.choice([4, 5, 6])
        chosen_valid = [primary_claim_type] + other_types[: n_valid - 1]
        for i, vt in enumerate(chosen_valid, start=1):
            c = _build_valid_claim(f"c{i}", vt, meta, style)
            original_claims.append(c)
            gt_claims.append(c)
            expected_labels.append({"claim_id": c.claim_id, "claim_type": c.claim_type.value, "is_valid": True, "mutation_kind": "none"})
    elif scenario_kind == "single_fault":
        n_total = rng.choice([4, 5, 6])
        chosen_valid = other_types[: n_total - 1]
        cid = 1
        for vt in chosen_valid:
            c = _build_valid_claim(f"c{cid}", vt, meta, style)
            cid += 1
            original_claims.append(c)
            gt_claims.append(c)
            expected_labels.append({"claim_id": c.claim_id, "claim_type": c.claim_type.value, "is_valid": True, "mutation_kind": "none"})
        valid = _build_valid_claim(f"c{cid}", primary_claim_type, meta, style)
        mutated, mut_kind = _mutate_claim(valid, meta, rng, style)
        original_claims.append(mutated)
        gt_claims.append(valid)
        expected_labels.append({"claim_id": mutated.claim_id, "claim_type": valid.claim_type.value, "is_valid": False, "mutation_kind": mut_kind})
    else:
        num_mut = rng.choice([2, 3, 4])
        num_valid = rng.choice([3, 4])
        chosen_mut = [primary_claim_type] + other_types[: num_mut - 1]
        chosen_valid = other_types[num_mut - 1 : num_mut - 1 + num_valid]
        cid = 1
        for vt in chosen_valid:
            c = _build_valid_claim(f"c{cid}", vt, meta, style)
            cid += 1
            original_claims.append(c)
            gt_claims.append(c)
            expected_labels.append({"claim_id": c.claim_id, "claim_type": c.claim_type.value, "is_valid": True, "mutation_kind": "none"})
        for mt in chosen_mut:
            valid = _build_valid_claim(f"c{cid}", mt, meta, style)
            cid += 1
            mutated, mut_kind = _mutate_claim(valid, meta, rng, style)
            original_claims.append(mutated)
            gt_claims.append(valid)
            expected_labels.append({"claim_id": mutated.claim_id, "claim_type": valid.claim_type.value, "is_valid": False, "mutation_kind": mut_kind})

    gt_graph = GroundTruthGraph(bundle)
    verifier = StrictClaimVerifier(gt_graph)
    slicer = ContextConeSlicer(gt_graph)

    ver_res = verifier.verify(original_claims)
    sliced = slicer.slice_for_claims(original_claims, max_hops=2)

    return {
        "sample_id": sample_id,
        "repo_id": repo_id,
        "split": split,
        "domain": spec.name,
        "framework": meta["framework"],
        "openapi_version": meta["oa_version"],
        "prose_style": style,
        "scenario_kind": scenario_kind,
        "primary_claim_type": primary_claim_type.value,
        "expected_pass": all(lbl["is_valid"] for lbl in expected_labels),
        "expected_labels": expected_labels,
        "bundle": bundle.model_dump(mode="json"),
        "original_claims": [c.model_dump(mode="json") for c in original_claims],
        "ground_truth_claims": [c.model_dump(mode="json") for c in gt_claims],
        "counterexamples": [cx.model_dump(mode="json") for cx in ver_res.counterexamples],
        "sliced_context": sliced.context_text,
        "full_token_estimate": sliced.full_token_estimate,
        "sliced_token_estimate": sliced.sliced_token_estimate,
        "token_reduction_pct": sliced.token_reduction_pct,
        "slice_latency_ms": sliced.slice_latency_ms,
    }


def generate_dataset_splits(
    train_count: int = 10000,
    bench_count: int = 500,
    train_seed: int = 42,
    bench_seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate strictly disjoint train (18 domains) and held-out bench (6 unseen domains)."""
    train_rng = random.Random(train_seed)
    bench_rng = random.Random(bench_seed)

    train_rows = [generate_scenario(i, split="train", rng=train_rng) for i in range(train_count)]
    bench_rows = [generate_scenario(i, split="bench", rng=bench_rng) for i in range(bench_count)]

    train_ids = {r["repo_id"] for r in train_rows}
    bench_ids = {r["repo_id"] for r in bench_rows}
    if train_ids & bench_ids:
        raise RuntimeError("Zero-leakage invariant violated: overlapping repo_ids.")

    train_domains = {r["domain"] for r in train_rows}
    bench_domains = {r["domain"] for r in bench_rows}
    if train_domains & bench_domains:
        raise RuntimeError(f"Unseen-domain invariant violated: {sorted(train_domains & bench_domains)}")

    return train_rows, bench_rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as UTF-8 JSONL (transparently gzip-compressed when suffix is .gz)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    else:
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
