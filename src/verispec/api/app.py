"""FastAPI REST + SSE live verification and CEGIS repair service for VeriSpec."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlencode

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from verispec import __version__
from verispec.api.github_client import GitHubAPIError, GitHubClient
from verispec.api.prompt_guard import (
    PromptInjectionAlert,
    extract_urls,
    sanitize_repaired_claim_fields,
    scan_bundle_and_claims_for_injection,
)
from verispec.api.risk_overview import (
    RiskOverviewRequest,
    RiskOverviewResponse,
    generate_risk_overview,
    resolve_keep_alive,
    resolve_risk_model,
)
from verispec.api.security import (
    RateLimiter,
    SecretVault,
    _SCRYPT_N,
    dummy_verify_password,
    generate_token,
    get_client_ip,
    hash_password,
    hash_token,
    load_rate_limits_from_env,
    parse_github_repo_input,
    resolve_allowed_scan_path,
    resolve_proxy_mode,
    validate_password_policy,
    verify_password,
)
from verispec.api.store import AuditStore, DuplicateEmailError, LastAdminError
from verispec.cegis.llm_client import (
    BaseLLMClient,
    DeterministicRepairMockClient,
    OpenAICompatibleClient,
)
from verispec.cegis.repair_loop import (
    CEGISRepairLoop,
    REPAIR_RESPONSE_SCHEMA,
    _SYSTEM_PROMPT,
    _apply_repair_response,
    _build_repair_prompt,
    _format_fail_closed_summary,
    _format_removed_claims_summary,
    _invoke_generate_json,
    _render_claims_text,
)
from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import (
    ArtifactBundle,
    CEGISResult,
    CEGISRound,
    Claim,
    ClaimType,
    GroundTruthFact,
    RemovedClaim,
    SlicedContext,
    VerificationResult,
)
from verispec.verifier.engine import StrictClaimVerifier

_DEFAULT_DB_PATH = Path("results/verispec_audit.db")
_DEFAULT_RESULTS_DIR = Path("results")
_DEFAULT_LLM_MODEL = "verispec-gemma4:e4b"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_STATIC_DIR = _REPO_ROOT / "frontend" / "dist"
_DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
_SESSION_COOKIE_NAME = "verispec_session"
_CSRF_COOKIE_NAME = "verispec_csrf"
_OAUTH_STATE_COOKIE_NAME = "verispec_gh_oauth_state"
_SESSION_TTL_SECONDS = 7 * 24 * 60 * 60
_MAX_REQUEST_BODY_BYTES = 5 * 1024 * 1024
_ALLOWED_API_KEY_SCOPES = frozenset({"read", "verify", "github", "account", "admin"})
_MAX_API_KEY_SCOPES = 5
_RL_AUDIT_THROTTLE_SECONDS = 30.0
_INTERNAL_URL_MARKERS = ("http://", "https://", "localhost", "127.0.0.1", "ollama:")
_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "img-src 'self' data: https://avatars.githubusercontent.com; "
    "connect-src 'self'; "
    "font-src 'self' data: https://fonts.gstatic.com; "
    "media-src 'self' data: blob:; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)
_GPU_CACHE_TTL_SECONDS = 5.0
_GPU_CACHE_NONE_TTL_SECONDS = 2.0
_gpu_cache_lock = threading.Lock()
_gpu_cache_ts: float = 0.0
_gpu_cache_val: dict[str, Any] | None = None


def _is_truthy(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _probe_available_models(base_url: str, timeout: float = 1.5) -> tuple[bool, list[str]]:
    """Best-effort probe against Ollama /api/tags or OpenAI /v1/models."""
    url = base_url.rstrip("/")
    if not url:
        return False, []
    candidates = [f"{url}/models"] if url.endswith("/v1") else [f"{url}/api/tags", f"{url}/v1/models"]
    for endpoint in candidates:
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.get(endpoint)
                if resp.status_code >= 400:
                    continue
                payload = resp.json()
                models: list[str] = []
                if isinstance(payload, dict):
                    if isinstance(payload.get("models"), list):
                        for item in payload["models"]:
                            if isinstance(item, dict) and item.get("name"):
                                models.append(str(item["name"]))
                    elif isinstance(payload.get("data"), list):
                        for item in payload["data"]:
                            if isinstance(item, dict) and item.get("id"):
                                models.append(str(item["id"]))
                return True, models
        except (httpx.HTTPError, ValueError):
            continue
    return False, []


def _probe_llm_ready(base_url: str, timeout: float = 1.5) -> bool:
    """Best-effort readiness check against an OpenAI-compatible or Ollama server."""
    ready, _ = _probe_available_models(base_url, timeout=timeout)
    return ready


def _ollama_root_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    return url[:-3].rstrip("/") if url.endswith("/v1") else url


def _probe_loaded_models(base_url: str, timeout: float = 1.0) -> list[str]:
    """Best-effort probe against Ollama /api/ps for currently VRAM-resident models."""
    root = _ollama_root_url(base_url)
    if not root:
        return []
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(f"{root}/api/ps")
            if resp.status_code >= 400:
                return []
            payload = resp.json()
            models: list[str] = []
            if isinstance(payload, dict) and isinstance(payload.get("models"), list):
                for item in payload["models"]:
                    if isinstance(item, dict):
                        name = item.get("name") or item.get("model")
                        if name:
                            models.append(str(name))
            return models
    except (httpx.HTTPError, ValueError):
        return []


def _unload_ollama_models(base_url: str, models: list[str], timeout: float = 5.0) -> list[str]:
    """Request Ollama to immediately evict the specified models from VRAM (keep_alive=0)."""
    root = _ollama_root_url(base_url)
    if not root or not models:
        return []
    unloaded: list[str] = []
    with httpx.Client(timeout=timeout) as client:
        for model_name in models:
            try:
                resp = client.post(
                    f"{root}/api/generate",
                    json={"model": model_name, "keep_alive": 0},
                )
                if resp.status_code < 400:
                    unloaded.append(model_name)
            except (httpx.HTTPError, ValueError):
                continue
    return unloaded


def _parse_int_or_float(raw: str) -> int | float | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        val = float(cleaned)
        return int(val) if val.is_integer() else round(val, 2)
    except ValueError:
        return None


def _probe_gpu(timeout: float = 4.0, ttl_seconds: float | None = None) -> dict[str, Any] | None:
    """Probe primary NVIDIA GPU telemetry via nvidia-smi with a short TTL cache."""
    global _gpu_cache_ts, _gpu_cache_val
    now = time.monotonic()
    with _gpu_cache_lock:
        effective_ttl = (
            ttl_seconds
            if ttl_seconds is not None
            else (_GPU_CACHE_TTL_SECONDS if _gpu_cache_val is not None else _GPU_CACHE_NONE_TTL_SECONDS)
        )
        if _gpu_cache_ts > 0.0 and (now - _gpu_cache_ts) < effective_ttl:
            return _gpu_cache_val

    result: dict[str, Any] | None = None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            line = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                result = {
                    "name": parts[0],
                    "vram_used_mb": _parse_int_or_float(parts[1]),
                    "vram_total_mb": _parse_int_or_float(parts[2]),
                    "gpu_util_pct": _parse_int_or_float(parts[3]),
                }
    except (OSError, subprocess.SubprocessError):
        result = None

    with _gpu_cache_lock:
        _gpu_cache_ts = time.monotonic()
        _gpu_cache_val = result
    return result


def _build_llm_client(
    *,
    use_mock_override: bool | None = None,
    model_override: str | None = None,
) -> tuple[BaseLLMClient, str, str, str]:
    mock_mode = (
        use_mock_override
        if use_mock_override is not None
        else _is_truthy(os.getenv("VERISPEC_MOCK_LLM"), default=True)
    )
    base_url = os.getenv("VERISPEC_LLM_BASE_URL", "http://localhost:11434")
    model = (model_override or os.getenv("VERISPEC_LLM_MODEL", _DEFAULT_LLM_MODEL)).strip() or _DEFAULT_LLM_MODEL
    api_key = os.getenv("VERISPEC_LLM_API_KEY", "ollama")

    if mock_mode:
        return DeterministicRepairMockClient(), "mock", base_url, "deterministic-mock"

    client = OpenAICompatibleClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
    )
    return client, "openai_compatible", base_url, model


class VerifyRequest(BaseModel):
    bundle: ArtifactBundle
    claims: list[Claim]
    max_hops: int = Field(default=2, ge=0, le=5)


class VerifyResponse(BaseModel):
    run_id: str
    verification: VerificationResult
    sliced_context: SlicedContext
    created_at: str


class CEGISRequest(BaseModel):
    bundle: ArtifactBundle
    claims: list[Claim]
    max_rounds: int = Field(default=3, ge=0, le=10)
    max_hops: int = Field(default=2, ge=0, le=5)
    use_mock_llm: bool | None = None
    model_override: str | None = None


class CEGISResponse(BaseModel):
    run_id: str
    result: CEGISResult
    sliced_context: SlicedContext
    llm_mode: str
    llm_model: str
    created_at: str


class ExtractRequest(BaseModel):
    bundle: ArtifactBundle


class ParsePRRequest(BaseModel):
    pr_markdown: str = Field(max_length=50_000)
    repo_id: str | None = None


class ScanRepoRequest(BaseModel):
    repo_path: str
    max_python_files: int = Field(default=25, ge=1, le=60)


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=1, max_length=128)
    display_name: str = Field(default="", max_length=80)
    org_name: str | None = Field(default=None, max_length=80)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class ProfileUpdateRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=80)


class CreateAPIKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    scopes: list[str] | None = None


class GitHubPATConnectRequest(BaseModel):
    token: str = Field(min_length=8, max_length=512)


class GitHubFetchRepoRequest(BaseModel):
    repo: str = Field(min_length=3, max_length=512)
    ref: str | None = Field(default=None, max_length=200)
    pr_number: int | None = Field(default=None, ge=1)
    max_python_files: int = Field(default=25, ge=1, le=60)


class AdminUserUpdateRequest(BaseModel):
    role: str | None = None
    is_active: bool | None = None


_SCAN_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    "models",
    ".mypy_cache",
    ".pytest_cache",
    "artifacts",
    "results",
}
_SCAN_MAX_FILE_BYTES = 200 * 1024
_SCAN_MAX_WALKED_FILES = 400
_SCAN_MAX_TOTAL_BYTES = 4 * 1024 * 1024
_ROUTE_PRIORITY_KEYWORDS = (
    "@app.",
    "@router.",
    "FastAPI",
    "Flask",
    "APIRouter",
    "Blueprint",
)

_RULE_CATALOG: list[dict[str, Any]] = [
    {
        "rule_id": "ENDPOINT",
        "claim_type": ClaimType.ENDPOINT.value,
        "title": "API Endpoint Existence & Method",
        "violation_types": [
            "ENDPOINT_NOT_FOUND",
            "WRONG_HTTP_METHOD",
            "ENDPOINT_HANDLER_MISMATCH",
        ],
        "description": "Verifies claimed HTTP method, normalized route path, and optional handler function against extracted FastAPI/Flask AST routes and OpenAPI paths.",
        "extractors": ["ast_extractor", "openapi_extractor"],
        "severity": "error",
        "example_catch": {
            "claim": "PUT /items creates a new item",
            "violation_type": "WRONG_HTTP_METHOD",
            "ground_truth": "POST /items",
        },
    },
    {
        "rule_id": "PARAMETER",
        "claim_type": ClaimType.PARAMETER.value,
        "title": "Endpoint Parameter Contract",
        "violation_types": [
            "ENDPOINT_NOT_FOUND",
            "PARAMETER_NOT_FOUND",
            "PARAMETER_REQUIRED_MISMATCH",
            "PARAMETER_LOCATION_MISMATCH",
            "PARAMETER_TYPE_MISMATCH",
        ],
        "description": "Checks parameter name, required flag, transport location (path/query/header), and normalized type against merged AST and OpenAPI signatures.",
        "extractors": ["ast_extractor", "openapi_extractor"],
        "severity": "error",
        "example_catch": {
            "claim": "POST /orders accepts required integer param 'amt'",
            "violation_type": "PARAMETER_NOT_FOUND",
            "ground_truth": "amount (float)",
        },
    },
    {
        "rule_id": "RESPONSE_STATUS",
        "claim_type": ClaimType.RESPONSE_STATUS.value,
        "title": "HTTP Response Status Code",
        "violation_types": [
            "ENDPOINT_NOT_FOUND",
            "STATUS_CODE_MISMATCH",
        ],
        "description": "Validates claimed HTTP status codes against decorator status_code overrides and OpenAPI response definitions (defaults to 200 when unspecified).",
        "extractors": ["ast_extractor", "openapi_extractor"],
        "severity": "error",
        "example_catch": {
            "claim": "POST /items returns HTTP 200",
            "violation_type": "STATUS_CODE_MISMATCH",
            "ground_truth": "201",
        },
    },
    {
        "rule_id": "SYMBOL_SIGNATURE",
        "claim_type": ClaimType.SYMBOL_SIGNATURE.value,
        "title": "Python Symbol Signature",
        "violation_types": [
            "SYMBOL_NOT_FOUND",
            "SYMBOL_ASYNC_MISMATCH",
            "SYMBOL_PARAMS_MISMATCH",
            "SYMBOL_RETURN_TYPE_MISMATCH",
        ],
        "description": "Verifies function or method existence, async/sync qualifier, ordered parameter names, and return type annotations from Python AST.",
        "extractors": ["ast_extractor"],
        "severity": "error",
        "example_catch": {
            "claim": "async def cancel_order(order_id) -> str",
            "violation_type": "SYMBOL_RETURN_TYPE_MISMATCH",
            "ground_truth": "bool",
        },
    },
    {
        "rule_id": "DB_SCHEMA",
        "claim_type": ClaimType.DB_SCHEMA.value,
        "title": "SQL Table, Column & Constraints",
        "violation_types": [
            "TABLE_NOT_FOUND",
            "COLUMN_NOT_FOUND",
            "COLUMN_TYPE_MISMATCH",
            "CONSTRAINT_MISMATCH",
            "FOREIGN_KEY_MISMATCH",
        ],
        "description": "Cross-checks claimed database tables, columns, normalized SQL types, NOT NULL, PRIMARY KEY, UNIQUE, and FOREIGN KEY constraints against parsed DDL.",
        "extractors": ["sql_extractor"],
        "severity": "error",
        "example_catch": {
            "claim": "orders.user_id is nullable VARCHAR",
            "violation_type": "COLUMN_TYPE_MISMATCH",
            "ground_truth": "BIGINT NOT NULL",
        },
    },
    {
        "rule_id": "DB_INDEX",
        "claim_type": ClaimType.DB_INDEX.value,
        "title": "SQL Index Structure & Uniqueness",
        "violation_types": [
            "INDEX_NOT_FOUND",
            "INDEX_TABLE_MISMATCH",
            "INDEX_UNIQUE_MISMATCH",
            "INDEX_COLUMNS_MISMATCH",
        ],
        "description": "Verifies index existence, target table, UNIQUE flag, and exact indexed column ordering against parsed CREATE INDEX statements.",
        "extractors": ["sql_extractor"],
        "severity": "error",
        "example_catch": {
            "claim": "UNIQUE INDEX idx_orders_user_status on orders (status, user_id)",
            "violation_type": "INDEX_COLUMNS_MISMATCH",
            "ground_truth": "(user_id, status)",
        },
    },
    {
        "rule_id": "TEST_METRIC",
        "claim_type": ClaimType.TEST_METRIC.value,
        "title": "Pytest Results & Coverage Metrics",
        "violation_types": [
            "TEST_SUMMARY_NOT_FOUND",
            "TEST_COUNT_MISMATCH",
            "COVERAGE_NOT_FOUND",
            "COVERAGE_MISMATCH",
        ],
        "description": "Compares claimed passed/failed/skipped/errors/total counts and coverage percentage (0.1% tolerance) directly against parsed pytest output logs.",
        "extractors": ["test_log_extractor"],
        "severity": "error",
        "example_catch": {
            "claim": "42 tests pass with 98% coverage",
            "violation_type": "TEST_COUNT_MISMATCH",
            "ground_truth": "40 passed, 1 failed, 90.0% coverage",
        },
    },
    {
        "rule_id": "AUTH_GUARD",
        "claim_type": ClaimType.AUTH_GUARD.value,
        "title": "Endpoint Authentication & Security Guards",
        "violation_types": [
            "ENDPOINT_NOT_FOUND",
            "AUTH_GUARD_MISMATCH",
            "AUTH_GUARD_MISSING",
        ],
        "description": "Checks claimed public/unauthenticated status or required Depends/Security auth guards against FastAPI/Flask decorators and OpenAPI security schemes.",
        "extractors": ["ast_extractor", "openapi_extractor"],
        "severity": "error",
        "example_catch": {
            "claim": "DELETE /admin/users is public (no auth required)",
            "violation_type": "AUTH_GUARD_MISMATCH",
            "ground_truth": "require_admin",
        },
    },
]

_PR_ENDPOINT_RE = re.compile(
    r"\b(GET|POST|PUT|DELETE|PATCH|OPTIONS|HEAD)\s+(/[a-zA-Z0-9_\-{}/.:*]+)",
    re.IGNORECASE,
)
_PR_STATUS_RE = re.compile(
    r"(?:HTTP|status(?:\s+code)?|status_code\s*=|returns?|response(?:\s+code)?|->)\s*`?([1-5]\d{2})`?\b",
    re.IGNORECASE,
)
_PR_PUBLIC_RE = re.compile(
    r"\b(public|no\s+auth(?:entication)?|unauthenticated|without\s+auth(?:entication)?|anonymous)\b",
    re.IGNORECASE,
)
_PR_AUTH_REQ_RE = re.compile(
    r"(?:requires?|guarded\s+by|protected\s+by|auth(?:entication)?\s*(?:via|using|with|:)|Depends\()\s*[@`'\"]?([a-zA-Z_][a-zA-Z0-9_]*)",
    re.IGNORECASE,
)
_PR_INDEX_RE = re.compile(
    r"\b(unique\s+)?index\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?\s+on\s+`?([a-zA-Z_][a-zA-Z0-9_.]*)`?\s*\(([^)]+)\)",
    re.IGNORECASE,
)
_PR_COL_RE = re.compile(
    r"\bcolumn\s+`?([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)`?",
    re.IGNORECASE,
)
_PR_TABLE_RE = re.compile(
    r"\b(?:table|creates?\s+table)\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?",
    re.IGNORECASE,
)
_PR_SQL_TYPE_RE = re.compile(
    r"\b(BIGSERIAL|SERIAL|UUID|VARCHAR\(\d+\)|CHAR\(\d+\)|TEXT|INTEGER|INT|BIGINT|SMALLINT|BOOLEAN|BOOL|TIMESTAMPTZ|TIMESTAMP|NUMERIC(?:\(\d+,\s*\d+\))?|REAL|DOUBLE\s+PRECISION|JSONB|JSON)\b",
    re.IGNORECASE,
)
_PR_PARAM_RE = re.compile(
    r"\bparam(?:eter)?\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?(?:\s+(?:in|location)\s+`?(path|query|header|cookie)`?)?",
    re.IGNORECASE,
)
_PR_FUNC_RE = re.compile(
    r"\b(async\s+)?def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)(?:\s*->\s*`?([a-zA-Z0-9_\[\]|.,\s]+?)`?)?(?=\s|$|[;,`])",
)
_PR_PASSED_RE = re.compile(
    r"\b(\d+)\s+(?:tests?\s+pass(?:ed|ing)?|passed)\b",
    re.IGNORECASE,
)
_PR_FAILED_RE = re.compile(
    r"\b(\d+)\s+(?:tests?\s+fail(?:ed|ing)?|failed)\b",
    re.IGNORECASE,
)
_PR_COV_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?)\s*%\s*(?:test\s+|code\s+)?coverage|coverage(?:\s+(?:of|is|at|:))?\s*(\d+(?:\.\d+)?)\s*%)",
    re.IGNORECASE,
)


def _summarize_fact(fact: GroundTruthFact) -> str:
    attrs = fact.attributes
    if fact.kind in {"route", "openapi_endpoint"}:
        status = attrs.get("status_code") or attrs.get("status_codes") or ""
        guards = attrs.get("auth_guards") or attrs.get("security") or []
        parts = [fact.key]
        if status:
            parts.append(f"status={status}")
        if guards:
            parts.append(f"auth={','.join(str(g) for g in guards)}")
        return " | ".join(parts)
    if fact.kind == "auth_guard":
        guards = attrs.get("auth_guards") or []
        return f"{fact.key}: {', '.join(str(g) for g in guards)}"
    if fact.kind == "sql_table":
        cols = attrs.get("column_names") or list((attrs.get("columns") or {}).keys())
        return f"Table {fact.key} ({len(cols)} cols: {', '.join(str(c) for c in cols[:6])})"
    if fact.kind == "sql_index":
        cols = ", ".join(str(c) for c in (attrs.get("columns") or []))
        uq = "UNIQUE " if attrs.get("unique") else ""
        return f"{uq}INDEX {fact.key} ON {attrs.get('table', '')} ({cols})"
    if fact.kind == "python_symbol":
        return str(attrs.get("signature") or fact.key)[:160]
    if fact.kind == "pytest_summary":
        passed = attrs.get("passed", 0)
        failed = attrs.get("failed", 0)
        cov = attrs.get("coverage_pct")
        cov_str = f", coverage={cov}%" if cov is not None else ""
        return f"{passed} passed, {failed} failed{cov_str}"
    first_line = next((ln.strip() for ln in fact.snippet.splitlines() if ln.strip()), fact.key)
    return first_line[:160]


def _serialize_fact(fact: GroundTruthFact) -> dict[str, Any]:
    return {
        "fact_id": fact.fact_id,
        "kind": fact.kind,
        "key": fact.key,
        "file_path": fact.file_path,
        "line_start": fact.line_start,
        "summary": _summarize_fact(fact),
        "attributes": fact.attributes,
    }


def _parse_pr_markdown(pr_markdown: str, repo_id: str | None = None) -> tuple[list[Claim], list[str]]:
    claims: list[Claim] = []
    notes: list[str] = []
    seen_keys: set[tuple[str, str, str]] = set()
    counter = 0

    def _add(
        claim_type: ClaimType,
        target: str,
        text: str,
        attributes: dict[str, Any],
        source_span: str = "",
        dedup_extra: str = "",
    ) -> None:
        nonlocal counter
        key = (claim_type.value, target.lower(), dedup_extra.lower())
        if key in seen_keys:
            return
        seen_keys.add(key)
        counter += 1
        claims.append(
            Claim(
                claim_id=f"pr_c{counter}",
                claim_type=claim_type,
                text=text.strip()[:300],
                target=target,
                attributes=attributes,
                source_span=source_span[:160],
            )
        )

    last_endpoint: tuple[str, str] | None = None
    test_passed: int | None = None
    test_failed: int | None = None
    test_coverage: float | None = None
    test_snippets: list[str] = []

    raw_lines = (pr_markdown or "").splitlines()
    for line_no, raw_line in enumerate(raw_lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue
        cleaned = re.sub(r"^[-*+]\s+", "", line)
        cleaned = re.sub(r"^\d+\.\s+", "", cleaned)
        span = f"PR line {line_no}"

        # Endpoints on this line
        ep_matches = list(_PR_ENDPOINT_RE.finditer(cleaned))
        line_endpoint: tuple[str, str] | None = None
        for m in ep_matches:
            method = m.group(1).upper()
            path = m.group(2).rstrip(".,;:`'\")")
            target = f"{method} {path}"
            line_endpoint = (method, path)
            last_endpoint = line_endpoint
            _add(
                ClaimType.ENDPOINT,
                target,
                cleaned,
                {"method": method, "path": path},
                source_span=span,
            )

        active_ep = line_endpoint or last_endpoint

        # Response status code
        if active_ep is not None:
            for sm in _PR_STATUS_RE.finditer(cleaned):
                code = int(sm.group(1))
                method, path = active_ep
                if line_endpoint is not None or re.search(r"\b(http|status|returns?)\b", cleaned, re.IGNORECASE):
                    _add(
                        ClaimType.RESPONSE_STATUS,
                        f"{method} {path}",
                        cleaned,
                        {"method": method, "path": path, "status_code": code},
                        source_span=span,
                        dedup_extra=str(code),
                    )
                    break

        # Auth guard (public / unauthenticated or required dependency)
        if active_ep is not None:
            method, path = active_ep
            if _PR_PUBLIC_RE.search(cleaned):
                _add(
                    ClaimType.AUTH_GUARD,
                    f"{method} {path}",
                    cleaned,
                    {"method": method, "path": path, "auth_guard": "public", "required": False},
                    source_span=span,
                    dedup_extra="public",
                )
            else:
                am = _PR_AUTH_REQ_RE.search(cleaned)
                if am:
                    guard_name = am.group(1).strip()
                    if guard_name.lower() not in {"a", "an", "the", "no", "none", "auth", "authentication"}:
                        _add(
                            ClaimType.AUTH_GUARD,
                            f"{method} {path}",
                            cleaned,
                            {"method": method, "path": path, "auth_guard": guard_name},
                            source_span=span,
                            dedup_extra=guard_name,
                        )

        # Parameters (when anchored to an endpoint)
        if active_ep is not None:
            pm = _PR_PARAM_RE.search(cleaned)
            if pm:
                method, path = active_ep
                pname = pm.group(1)
                pattrs: dict[str, Any] = {"method": method, "path": path, "name": pname}
                if pm.group(2):
                    pattrs["in"] = pm.group(2).lower()
                if re.search(r"\brequired\b", cleaned, re.IGNORECASE):
                    pattrs["required"] = True
                elif re.search(r"\boptional\b", cleaned, re.IGNORECASE):
                    pattrs["required"] = False
                _add(
                    ClaimType.PARAMETER,
                    f"{method} {path}",
                    cleaned,
                    pattrs,
                    source_span=span,
                    dedup_extra=pname,
                )

        # SQL index
        for im in _PR_INDEX_RE.finditer(cleaned):
            is_unique = bool(im.group(1))
            idx_name = im.group(2)
            tbl = im.group(3).split(".")[-1]
            cols = [c.strip().split()[0].strip("`'\"").lower() for c in im.group(4).split(",") if c.strip()]
            _add(
                ClaimType.DB_INDEX,
                idx_name,
                cleaned,
                {"index_name": idx_name, "table": tbl, "columns": cols, "unique": is_unique},
                source_span=span,
            )

        # SQL table / column schema
        col_matched = False
        for cm in _PR_COL_RE.finditer(cleaned):
            col_matched = True
            tbl, col = cm.group(1), cm.group(2)
            attrs: dict[str, Any] = {"table": tbl, "column": col}
            tm = _PR_SQL_TYPE_RE.search(cleaned)
            if tm:
                attrs["type"] = tm.group(1).upper()
            if re.search(r"\bnot\s+null\b", cleaned, re.IGNORECASE):
                attrs["not_null"] = True
            if re.search(r"\bprimary\s+key\b", cleaned, re.IGNORECASE):
                attrs["primary_key"] = True
            if re.search(r"\bunique\b", cleaned, re.IGNORECASE):
                attrs["unique"] = True
            _add(
                ClaimType.DB_SCHEMA,
                f"{tbl}.{col}",
                cleaned,
                attrs,
                source_span=span,
            )
        if not col_matched:
            for tm_tbl in _PR_TABLE_RE.finditer(cleaned):
                tbl = tm_tbl.group(1)
                if tbl.lower() not in {"on", "for", "and", "or", "with", "in", "to"}:
                    _add(
                        ClaimType.DB_SCHEMA,
                        tbl,
                        cleaned,
                        {"table": tbl},
                        source_span=span,
                    )

        # Python symbol signature
        for fm in _PR_FUNC_RE.finditer(cleaned):
            is_async = bool(fm.group(1))
            fname = fm.group(2)
            raw_params = fm.group(3).strip()
            ret = fm.group(4).strip() if fm.group(4) else None
            pnames = [
                p.strip().split(":")[0].split("=")[0].strip()
                for p in raw_params.split(",")
                if p.strip()
            ]
            sattrs: dict[str, Any] = {
                "name": fname,
                "is_async": is_async,
                "param_names": pnames,
            }
            if ret:
                sattrs["return_type"] = ret
            _add(
                ClaimType.SYMBOL_SIGNATURE,
                fname,
                cleaned,
                sattrs,
                source_span=span,
            )

        # Test metrics (aggregated into a single pytest_summary claim)
        m_pass = _PR_PASSED_RE.search(cleaned)
        m_fail = _PR_FAILED_RE.search(cleaned)
        m_cov = _PR_COV_RE.search(cleaned)
        if m_pass:
            test_passed = int(m_pass.group(1))
            test_snippets.append(cleaned)
        if m_fail:
            test_failed = int(m_fail.group(1))
            test_snippets.append(cleaned)
        if m_cov:
            cov_str = m_cov.group(1) or m_cov.group(2)
            if cov_str:
                test_coverage = float(cov_str)
                test_snippets.append(cleaned)

    if test_passed is not None or test_failed is not None or test_coverage is not None:
        tattrs: dict[str, Any] = {}
        if test_passed is not None:
            tattrs["passed"] = test_passed
        if test_failed is not None:
            tattrs["failed"] = test_failed
        if test_coverage is not None:
            tattrs["coverage_pct"] = test_coverage
        _add(
            ClaimType.TEST_METRIC,
            "pytest_summary",
            "; ".join(dict.fromkeys(test_snippets)),
            tattrs,
            source_span="PR test summary",
        )

    if not claims:
        notes.append(
            "No structured verifiable claims detected in PR markdown. Try mentioning HTTP routes, status codes, auth requirements, SQL tables/indexes, function signatures, or pytest metrics."
        )
    elif repo_id:
        notes.append(f"Parsed {len(claims)} candidate claim(s) for repository '{repo_id}'.")
    else:
        notes.append(f"Parsed {len(claims)} candidate claim(s) from PR markdown.")

    return claims, notes


def _scan_local_repo(
    repo_path: str,
    max_python_files: int = 25,
    allowed_roots: list[Path] | None = None,
) -> tuple[ArtifactBundle, dict[str, Any]]:
    roots = allowed_roots if allowed_roots is not None else [_REPO_ROOT, Path.cwd().resolve()]
    root = resolve_allowed_scan_path(repo_path, roots)
    if not root.exists() or not root.is_dir():
        raise HTTPException(
            status_code=400,
            detail=f"Repository path does not exist or is not a directory: '{repo_path}'",
        )

    priority_py: list[tuple[str, str]] = []
    other_py: list[tuple[str, str]] = []
    openapi_candidates: list[tuple[int, str, str]] = []
    sql_chunks: list[tuple[str, str]] = []
    pytest_log = ""
    walked_files = 0
    total_read_bytes = 0
    cap_reached = False

    for dirpath, dirnames, filenames in os.walk(root):
        if walked_files >= _SCAN_MAX_WALKED_FILES or total_read_bytes >= _SCAN_MAX_TOTAL_BYTES:
            cap_reached = True
            break
        dirnames[:] = sorted(d for d in dirnames if d not in _SCAN_SKIP_DIRS)
        current_dir = Path(dirpath)
        for fname in sorted(filenames):
            if walked_files >= _SCAN_MAX_WALKED_FILES or total_read_bytes >= _SCAN_MAX_TOTAL_BYTES:
                cap_reached = True
                break
            walked_files += 1
            fpath = current_dir / fname
            try:
                if fpath.is_symlink() or not fpath.is_file():
                    continue
                resolved_file = fpath.resolve()
                if not resolved_file.is_relative_to(root):
                    continue
                fsize = resolved_file.stat().st_size
                if fsize > _SCAN_MAX_FILE_BYTES:
                    continue
                if total_read_bytes + fsize > _SCAN_MAX_TOTAL_BYTES:
                    cap_reached = True
                    continue
            except OSError:
                continue

            rel = resolved_file.relative_to(root).as_posix()
            lower = fname.lower()

            if lower.endswith(".py"):
                if len(priority_py) >= max_python_files and len(other_py) >= max_python_files:
                    continue
                try:
                    content = resolved_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                total_read_bytes += fsize
                if any(kw in content for kw in _ROUTE_PRIORITY_KEYWORDS):
                    if len(priority_py) < max_python_files:
                        priority_py.append((rel, content))
                else:
                    if len(other_py) < max_python_files:
                        other_py.append((rel, content))
            elif lower.endswith((".yaml", ".yml")):
                if len(openapi_candidates) >= 5:
                    continue
                try:
                    content = resolved_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                total_read_bytes += fsize
                if "openapi:" in content or "swagger:" in content or (
                    "openapi" in lower or "swagger" in lower
                ):
                    rank = 0 if ("openapi" in lower or "swagger" in lower) else 1
                    openapi_candidates.append((rank, rel, content))
            elif lower.endswith(".sql"):
                if len(sql_chunks) >= 20:
                    continue
                try:
                    content = resolved_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                total_read_bytes += fsize
                if content.strip():
                    sql_chunks.append((rel, content))
            elif not pytest_log and lower.startswith("pytest") and lower.endswith(".log"):
                try:
                    pytest_log = resolved_file.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                total_read_bytes += fsize

    priority_py.sort(key=lambda item: item[0])
    other_py.sort(key=lambda item: item[0])
    selected_py = dict((priority_py + other_py)[:max_python_files])

    openapi_yaml = ""
    if openapi_candidates:
        openapi_candidates.sort(key=lambda item: (item[0], item[1]))
        openapi_yaml = openapi_candidates[0][2]

    sql_chunks.sort(key=lambda item: item[0])
    sql_ddl = "\n\n".join(f"-- {rel}\n{content}" for rel, content in sql_chunks)

    bundle = ArtifactBundle(
        repo_id=root.name or "scanned-repo",
        python_files=selected_py,
        openapi_yaml=openapi_yaml,
        sql_ddl=sql_ddl,
        pytest_log=pytest_log,
    )
    stats = {
        "repo_id": bundle.repo_id,
        "python_files": len(selected_py),
        "has_openapi": bool(openapi_yaml),
        "has_sql": bool(sql_ddl),
        "has_pytest": bool(pytest_log),
        "walked_files": walked_files,
        "total_bytes": total_read_bytes,
        "capped": cap_reached,
    }
    return bundle, stats


def _sanitize_error_detail(exc: Exception, fallback: str) -> str:
    """Return a clean, token-free and internal-URL-free error string suitable for API/SSE responses."""
    raw = str(exc) or fallback
    for prefix in ("ghp_", "gho_", "ghu_", "ghs_", "github_pat_", "vs_live_", "sk-"):
        if prefix in raw:
            return fallback
    low = raw.lower()
    if any(marker in low for marker in _INTERNAL_URL_MARKERS):
        return fallback
    return raw[:240]


def _record_prompt_injection_audit(
    store: AuditStore,
    *,
    repo_id: str,
    alerts: list[PromptInjectionAlert],
    blocked: bool = False,
    principal: dict[str, Any] | None = None,
    ip_address: str | None = None,
) -> None:
    if not alerts and not blocked:
        return
    rules = sorted({a.rule_id for a in alerts})
    locations = sorted({a.source_location for a in alerts})[:20]
    detail_payload = json.dumps(
        {
            "alert_count": len(alerts),
            "rules": rules,
            "locations": locations,
            "blocked": blocked,
        }
    )
    store.record_security_event(
        action="security.prompt_injection_detected",
        status="blocked",
        org_id=principal.get("org_id") if principal else None,
        user_id=principal.get("user_id") if principal else None,
        actor_email=principal.get("email") if principal else None,
        resource_type="artifact_bundle",
        resource_id=repo_id,
        ip_address=ip_address,
        detail=detail_payload,
    )


def _iter_cegis_events(
    *,
    req: CEGISRequest,
    llm_client: BaseLLMClient,
    llm_mode: str,
    llm_model: str,
    store: AuditStore,
    user_id: str | None = None,
    org_id: str | None = None,
    actor_email: str | None = None,
    ip_address: str | None = None,
) -> Iterator[str]:
    graph = GroundTruthGraph(req.bundle)
    verifier = StrictClaimVerifier(graph)
    slicer = ContextConeSlicer(graph)

    current_claims = list(req.claims)
    initial_slice = slicer.slice_for_claims(current_claims, max_hops=req.max_hops)
    yield _sse_event(
        "slice",
        {
            "round_idx": 0,
            "phase": "initial",
            "sliced_context": initial_slice.model_dump(mode="json"),
        },
    )

    current_ver = verifier.verify(current_claims)
    initial_violations = len(current_ver.counterexamples)
    yield _sse_event(
        "verify",
        {
            "round_idx": 0,
            "passed": current_ver.passed,
            "total_claims": current_ver.total_claims,
            "verified_claims": current_ver.verified_claims,
            "failed_claims": current_ver.failed_claims,
            "violation_count": initial_violations,
            "verify_latency_ms": current_ver.verify_latency_ms,
        },
    )
    for ce in current_ver.counterexamples:
        yield _sse_event(
            "counterexample",
            {
                "round_idx": 0,
                "counterexample": ce.model_dump(mode="json"),
            },
        )

    history: list[CEGISRound] = [
        CEGISRound(
            round_idx=0,
            claims=list(current_claims),
            verification=current_ver,
            repaired_text=_render_claims_text(current_claims),
        )
    ]

    prev_failing_ids = {ce.claim_id for ce in current_ver.counterexamples}
    prev_passing_ids = {c.claim_id for c in current_claims} - prev_failing_ids
    total_regressions = 0
    any_tainted = False
    all_removed: list[RemovedClaim] = []
    prev_rejection_notes: list[str] = []

    if not current_ver.passed:
        for round_idx in range(1, req.max_rounds + 1):
            failing_ids = {ce.claim_id for ce in current_ver.counterexamples}
            failing_claims = [c for c in current_claims if c.claim_id in failing_ids]

            sliced = slicer.slice_for_claims(failing_claims, max_hops=req.max_hops)
            yield _sse_event(
                "slice",
                {
                    "round_idx": round_idx,
                    "phase": "repair",
                    "sliced_context": sliced.model_dump(mode="json"),
                },
            )

            user_prompt = _build_repair_prompt(
                sliced.context_text,
                failing_claims,
                current_ver.counterexamples,
                rejection_notes=prev_rejection_notes or None,
            )
            try:
                response = _invoke_generate_json(
                    llm_client, _SYSTEM_PROMPT, user_prompt, REPAIR_RESPONSE_SCHEMA
                )
            except (httpx.HTTPError, ValueError) as exc:
                yield _sse_event(
                    "error",
                    {
                        "round_idx": round_idx,
                        "error": _sanitize_error_detail(
                            exc,
                            f"LLM backend unavailable or returned invalid JSON ({llm_model}).",
                        ),
                        "llm_mode": llm_mode,
                        "llm_model": llm_model,
                    },
                )
                return

            round_rejections: list[str] = []
            updates, round_removed, round_tainted = _apply_repair_response(
                response,
                current_claims,
                current_ver.counterexamples,
                round_idx,
                rejection_notes_out=round_rejections,
            )
            prev_rejection_notes = round_rejections
            if round_tainted:
                any_tainted = True
            round_removed_ids = {rc.claim_id for rc in round_removed}
            all_removed.extend(round_removed)

            next_claims = [
                updates.get(c.claim_id, c)
                for c in current_claims
                if c.claim_id not in round_removed_ids
            ]
            next_ver = verifier.verify(next_claims)

            now_failing_ids = {ce.claim_id for ce in next_ver.counterexamples}
            round_regressions = len(prev_passing_ids & now_failing_ids)
            total_regressions += round_regressions
            prev_passing_ids = {c.claim_id for c in next_claims} - now_failing_ids

            current_claims = next_claims
            current_ver = next_ver

            cegis_round = CEGISRound(
                round_idx=round_idx,
                claims=list(current_claims),
                verification=current_ver,
                repaired_text=_render_claims_text(current_claims),
                removed_claim_ids=sorted(round_removed_ids),
            )
            history.append(cegis_round)

            yield _sse_event(
                "repair_round",
                {
                    "round_idx": round_idx,
                    "collateral_regressions": round_regressions,
                    "repaired_claim_ids": sorted(updates.keys()),
                    "removed_claim_ids": sorted(round_removed_ids),
                    "round": cegis_round.model_dump(mode="json"),
                },
            )
            yield _sse_event(
                "verify",
                {
                    "round_idx": round_idx,
                    "passed": current_ver.passed,
                    "total_claims": current_ver.total_claims,
                    "verified_claims": current_ver.verified_claims,
                    "failed_claims": current_ver.failed_claims,
                    "violation_count": len(current_ver.counterexamples),
                    "verify_latency_ms": current_ver.verify_latency_ms,
                },
            )
            for ce in current_ver.counterexamples:
                yield _sse_event(
                    "counterexample",
                    {
                        "round_idx": round_idx,
                        "counterexample": ce.model_dump(mode="json"),
                    },
                )

            if current_ver.passed:
                break

    converged = current_ver.passed
    final_text = _render_claims_text(current_claims)
    if all_removed:
        final_text += _format_removed_claims_summary(
            all_removed, all_removed=not current_claims
        )
    if not converged:
        final_text += _format_fail_closed_summary(current_ver.counterexamples)

    result = CEGISResult(
        converged=converged,
        initial_violations=initial_violations,
        final_violations=len(current_ver.counterexamples),
        rounds_used=len(history) - 1,
        collateral_regressions=total_regressions,
        final_claims=current_claims,
        final_text=final_text,
        history=history,
        was_tainted=any_tainted,
        removed_claims=all_removed,
    )

    if any_tainted:
        _record_prompt_injection_audit(
            store,
            repo_id=req.bundle.repo_id,
            alerts=[
                PromptInjectionAlert(
                    rule_id="CEGIS_OUTPUT_TAINTED",
                    severity="HIGH",
                    source_location="cegis:repair_output",
                    matched_preview="Sanitized tainted field or dropped disallowed attribute key in CEGIS repair output.",
                )
            ],
            blocked=True,
            principal=(
                {"user_id": user_id, "org_id": org_id, "email": actor_email}
                if user_id
                else None
            ),
            ip_address=ip_address,
        )

    persist_bundle = req.bundle.model_dump(mode="json") if user_id is not None else None
    persist_claims = (
        [c.model_dump(mode="json") for c in req.claims] if user_id is not None else None
    )
    run_id, created_at = store.record_cegis(
        repo_id=req.bundle.repo_id,
        result=result,
        sliced_context=initial_slice,
        llm_mode=llm_mode,
        bundle=persist_bundle,
        original_claims=persist_claims,
        user_id=user_id,
        org_id=org_id,
    )

    yield _sse_event(
        "done",
        {
            "run_id": run_id,
            "created_at": created_at,
            "llm_mode": llm_mode,
            "llm_model": llm_model,
            "result": result.model_dump(mode="json"),
            "sliced_context": initial_slice.model_dump(mode="json"),
        },
    )


def _is_production() -> bool:
    return os.getenv("VERISPEC_ENV", "").strip().lower() == "production"


def _parse_allowed_scan_roots(explicit: list[str | Path] | None) -> list[Path]:
    if explicit is not None:
        return [Path(p).expanduser().resolve() for p in explicit]
    if "VERISPEC_ALLOWED_SCAN_ROOTS" in os.environ:
        env_roots = os.environ["VERISPEC_ALLOWED_SCAN_ROOTS"].strip()
        if not env_roots:
            return []
        return [Path(p.strip()).expanduser().resolve() for p in env_roots.split(",") if p.strip()]
    if _is_production():
        return []
    roots: list[Path] = [_REPO_ROOT.resolve()]
    cwd = Path.cwd().resolve()
    if cwd not in roots:
        roots.append(cwd)
    return roots


def _cookie_secure_flag() -> bool:
    return _is_truthy(os.getenv("VERISPEC_COOKIE_SECURE"), default=False)


def _format_user_public(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "user_id": user["user_id"],
        "email": user["email"],
        "display_name": user["display_name"],
        "role": user["role"],
        "is_active": bool(user.get("is_active", True)),
        "org_id": user.get("org_id"),
        "org_name": user.get("org_name"),
        "org_slug": user.get("org_slug"),
        "created_at": user.get("created_at"),
        "last_login_at": user.get("last_login_at"),
    }


def _set_auth_cookies(response: Response, raw_session_token: str, csrf_token: str) -> None:
    secure = _cookie_secure_flag()
    response.set_cookie(
        key=_SESSION_COOKIE_NAME,
        value=raw_session_token,
        httponly=True,
        samesite="lax",
        secure=secure,
        max_age=_SESSION_TTL_SECONDS,
        path="/",
    )
    response.set_cookie(
        key=_CSRF_COOKIE_NAME,
        value=csrf_token,
        httponly=False,
        samesite="lax",
        secure=secure,
        max_age=_SESSION_TTL_SECONDS,
        path="/",
    )


def _clear_auth_cookies(response: Response) -> None:
    secure = _cookie_secure_flag()
    response.delete_cookie(
        key=_SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=secure,
    )
    response.delete_cookie(
        key=_CSRF_COOKIE_NAME,
        path="/",
        httponly=False,
        samesite="lax",
        secure=secure,
    )


def _classify_rate_limit_bucket(path: str) -> str:
    """Classify an /api/v1/* path into its rate-limiting bucket."""
    if path == "/api/v1/runtime/unload":
        return "admin_ops"
    if path == "/api/v1/auth" or path.startswith("/api/v1/auth/"):
        return "auth"
    if (
        path == "/api/v1/risk-overview"
        or path == "/api/v1/cegis"
        or path.startswith("/api/v1/cegis/")
    ):
        return "llm"
    if path == "/api/v1/github" or path.startswith("/api/v1/github/"):
        return "github"
    if path == "/api/v1/scan-repo":
        return "scan"
    return "api"


def _parse_trusted_proxies(raw: str | None = None) -> set[str]:
    text = raw if raw is not None else os.getenv("VERISPEC_TRUSTED_PROXIES", "")
    return {entry.strip() for entry in text.split(",") if entry.strip()}


def create_app(
    *,
    db_path: str | Path | None = None,
    results_dir: str | Path | None = None,
    static_dir: str | Path | None = None,
    llm_client: BaseLLMClient | None = None,
    llm_mode_override: str | None = None,
    allowed_scan_roots: list[str | Path] | None = None,
    github_transport: httpx.BaseTransport | None = None,
    rate_limit_enabled: bool | None = None,
    trust_proxy: bool | None = None,
) -> FastAPI:
    """Create and configure the VeriSpec FastAPI application."""
    resolved_db = Path(db_path or os.getenv("VERISPEC_DB_PATH", str(_DEFAULT_DB_PATH)))
    resolved_results = Path(
        results_dir or os.getenv("VERISPEC_RESULTS_DIR", str(_DEFAULT_RESULTS_DIR))
    )
    resolved_static = Path(
        static_dir or os.getenv("VERISPEC_STATIC_DIR", str(_DEFAULT_STATIC_DIR))
    )
    scan_roots = _parse_allowed_scan_roots(allowed_scan_roots)
    store = AuditStore(resolved_db)
    vault = SecretVault(resolved_db)
    rl_enabled = (
        rate_limit_enabled
        if rate_limit_enabled is not None
        else _is_truthy(os.getenv("VERISPEC_RATE_LIMIT_ENABLED"), default=True)
    )
    resolved_trust_proxy = (
        trust_proxy
        if trust_proxy is not None
        else _is_truthy(os.getenv("VERISPEC_TRUST_PROXY"), default=False)
    )
    resolved_proxy_mode = resolve_proxy_mode(resolved_trust_proxy)
    trusted_proxies = _parse_trusted_proxies()
    rate_limiter = RateLimiter(limits=load_rate_limits_from_env(), enabled=rl_enabled)
    rl_audit_lock = threading.Lock()
    rl_audit_last: dict[tuple[str, str], float] = {}
    gh_client = GitHubClient(transport=github_transport)

    # Optional env-configured bootstrap admin (idempotent).
    bootstrap_email = os.getenv("VERISPEC_ADMIN_EMAIL", "").strip().lower()
    bootstrap_password = os.getenv("VERISPEC_ADMIN_PASSWORD", "")
    if bootstrap_email and bootstrap_password:
        ok_pw, _ = validate_password_policy(bootstrap_password)
        if ok_pw and store.get_user_by_email(bootstrap_email) is None:
            try:
                store.register_user_atomic(
                    email=bootstrap_email,
                    display_name=os.getenv("VERISPEC_ADMIN_NAME", "Administrator"),
                    password_hash=hash_password(bootstrap_password),
                    org_name="VeriSpec Admin",
                    force_role="admin",
                )
            except DuplicateEmailError:
                pass

    raw_origins = os.getenv("VERISPEC_CORS_ORIGINS", "")
    cors_origins = (
        [o.strip() for o in raw_origins.split(",") if o.strip()]
        if raw_origins.strip()
        else list(_DEFAULT_CORS_ORIGINS)
    )

    api = FastAPI(
        title="VeriSpec Verification & CEGIS API",
        version=__version__,
        description="Deterministic specification verification, context-cone slicing, and CEGIS repair API.",
    )

    @api.middleware("http")
    async def request_body_limit(request: Request, call_next: Any) -> Any:
        cl_header = request.headers.get("content-length")
        if cl_header:
            try:
                if int(cl_header) > _MAX_REQUEST_BODY_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": "Request payload exceeds 5 MiB limit."},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )

        if request.method.upper() in {"POST", "PUT", "PATCH", "DELETE"}:
            original_receive = request._receive
            chunks: list[bytes] = []
            total = 0
            while True:
                message = await original_receive()
                if message.get("type") == "http.disconnect":
                    return JSONResponse(
                        status_code=499,
                        content={"detail": "Client disconnected before request body completed."},
                    )
                body = message.get("body", b"")
                if body:
                    total += len(body)
                    if total > _MAX_REQUEST_BODY_BYTES:
                        return JSONResponse(
                            status_code=413,
                            content={"detail": "Request payload exceeds 5 MiB limit."},
                        )
                    chunks.append(body)
                if not message.get("more_body", False):
                    break

            buffered = b"".join(chunks)
            sent = False

            async def _replay_receive() -> dict[str, Any]:
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": buffered, "more_body": False}
                return await original_receive()

            request._receive = _replay_receive

        return await call_next(request)

    @api.middleware("http")
    async def rate_limit_middleware(request: Request, call_next: Any) -> Any:
        path = request.url.path
        if (
            request.method.upper() != "OPTIONS"
            and (path == "/api/v1" or path.startswith("/api/v1/"))
        ):
            bucket = _classify_rate_limit_bucket(path)
            client_ip = get_client_ip(
                request,
                trust_proxy=resolved_trust_proxy,
                trusted_proxies=trusted_proxies,
                proxy_mode=resolved_proxy_mode,
            )
            client_key = f"ip:{client_ip}"
            decision = rate_limiter.check_decision(bucket, client_key)
            rl_headers = {
                "X-RateLimit-Limit": str(decision.limit),
                "X-RateLimit-Remaining": str(decision.remaining),
                "X-RateLimit-Reset": str(decision.reset_epoch),
            }
            if not decision.allowed:
                rl_headers["Retry-After"] = str(decision.retry_after)
                should_log = False
                now_mono = time.monotonic()
                throttle_key = (bucket, client_ip)
                with rl_audit_lock:
                    last_ts = rl_audit_last.get(throttle_key, 0.0)
                    if (now_mono - last_ts) >= _RL_AUDIT_THROTTLE_SECONDS:
                        if len(rl_audit_last) > 10_000:
                            rl_audit_last.clear()
                        rl_audit_last[throttle_key] = now_mono
                        should_log = True
                if should_log:
                    store.record_security_event(
                        action="security.rate_limit_exceeded",
                        status="blocked",
                        resource_type="endpoint",
                        resource_id=f"{bucket}:{path}",
                        ip_address=client_ip,
                        detail=json.dumps(
                            {
                                "bucket": bucket,
                                "path": path,
                                "method": request.method.upper(),
                                "limit": decision.limit,
                                "retry_after": decision.retry_after,
                            }
                        ),
                    )
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please retry later."},
                    headers=rl_headers,
                )
            response = await call_next(request)
            for hdr_name, hdr_val in rl_headers.items():
                response.headers[hdr_name] = hdr_val
            return response

        return await call_next(request)

    @api.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", _CSP_POLICY)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        if _cookie_secure_flag():
            response.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=63072000; includeSubDomains",
            )
        return response

    # Register CORSMiddleware AFTER all @api.middleware("http") decorators so it is the
    # outermost ASGI wrapper and error responses (429/413) also include CORS headers.
    api.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    api.state.store = store
    api.state.vault = vault
    api.state.rate_limiter = rate_limiter
    api.state.trust_proxy = resolved_trust_proxy
    api.state.proxy_mode = resolved_proxy_mode
    api.state.trusted_proxies = trusted_proxies
    api.state.github_client = gh_client
    api.state.allowed_scan_roots = scan_roots
    api.state.results_dir = resolved_results
    api.state.static_dir = resolved_static

    def _oauth_redirect_uri(request: Request) -> str:
        public_base = os.getenv("VERISPEC_PUBLIC_BASE_URL", "").strip().rstrip("/")
        if public_base:
            return f"{public_base}/api/v1/github/oauth/callback"
        if _is_production():
            raise HTTPException(
                status_code=503,
                detail="VERISPEC_PUBLIC_BASE_URL must be configured in production for GitHub OAuth.",
            )
        return str(request.url_for("github_oauth_callback"))

    def _enforce_llm_override_access(
        principal: dict[str, Any] | None,
        *,
        use_mock: bool | None,
        model_override: str | None,
    ) -> None:
        server_mock_default = _is_truthy(os.getenv("VERISPEC_MOCK_LLM"), default=True)
        if principal is None and use_mock is False and server_mock_default:
            raise HTTPException(
                status_code=403,
                detail="Authentication required to disable mock LLM mode.",
            )
        if model_override is not None and model_override.strip():
            if principal is None or principal.get("role") != "admin":
                raise HTTPException(
                    status_code=403,
                    detail="Admin privileges required to override LLM model.",
                )

    def _enforce_api_key_scopes(
        principal: dict[str, Any],
        required_scopes: tuple[str, ...] | None,
        *,
        require_admin: bool = False,
        allow_wildcard: bool = True,
    ) -> None:
        raw_scopes = principal.get("scopes") or []
        key_scopes = {str(s).strip() for s in raw_scopes if str(s).strip()}
        if require_admin:
            if "admin" not in key_scopes:
                raise HTTPException(
                    status_code=403,
                    detail="API key lacks required 'admin' scope.",
                )
            return
        if not required_scopes:
            return
        if allow_wildcard and "*" in key_scopes:
            return
        if any(scope in key_scopes for scope in required_scopes):
            return
        needed = " or ".join(f"'{s}'" for s in required_scopes)
        raise HTTPException(
            status_code=403,
            detail=f"API key lacks required scope: {needed}.",
        )

    def _resolve_principal(
        request: Request,
        *,
        require_auth: bool = False,
        require_admin: bool = False,
        verify_csrf: bool = False,
        required_scopes: tuple[str, ...] | None = None,
        allow_wildcard_scope: bool = True,
    ) -> dict[str, Any] | None:
        # 1. API Key via Authorization: Bearer vs_live_...
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            raw_key = auth_header[7:].strip()
            if not raw_key:
                raise HTTPException(status_code=401, detail="Invalid or revoked API key.")
            principal = store.get_principal_by_api_key_hash(hash_token(raw_key))
            if principal is None:
                raise HTTPException(status_code=401, detail="Invalid or revoked API key.")
            principal["auth_type"] = "api_key"
            if require_admin and principal.get("role") != "admin":
                raise HTTPException(status_code=403, detail="Admin privileges required.")
            _enforce_api_key_scopes(
                principal,
                required_scopes,
                require_admin=require_admin,
                allow_wildcard=allow_wildcard_scope,
            )
            return principal

        # 2. Session Cookie
        raw_session = request.cookies.get(_SESSION_COOKIE_NAME, "")
        if raw_session:
            sess = store.get_session_by_token_hash(hash_token(raw_session))
            if sess is not None:
                sess["auth_type"] = "session"
                if verify_csrf and request.method.upper() in {"POST", "PUT", "PATCH", "DELETE"}:
                    header_csrf = request.headers.get("x-csrf-token", "")
                    if not header_csrf or not hmac.compare_digest(header_csrf, str(sess["csrf_token"])):
                        raise HTTPException(status_code=403, detail="Invalid or missing CSRF token.")
                if require_admin and sess.get("role") != "admin":
                    raise HTTPException(status_code=403, detail="Admin privileges required.")
                return sess

        if require_auth or require_admin:
            raise HTTPException(status_code=401, detail="Authentication required.")
        return None

    def _resolve_llm(
        *,
        use_mock_override: bool | None = None,
        model_override: str | None = None,
    ) -> tuple[BaseLLMClient, str, str, str]:
        if use_mock_override is not None:
            return _build_llm_client(
                use_mock_override=use_mock_override,
                model_override=model_override,
            )
        if llm_client is not None:
            mode = llm_mode_override or "custom"
            return llm_client, mode, "", model_override or mode
        return _build_llm_client(model_override=model_override)

    def _get_decrypted_github_token(principal: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
        conn_row = store.get_github_connection(principal["user_id"])
        if conn_row is None:
            return None, None
        aad = SecretVault.build_aad(conn_row["user_id"], conn_row["org_id"], "github_token")
        try:
            token = vault.decrypt_secret(conn_row["token_ciphertext"], conn_row["token_nonce"], aad)
        except ValueError as exc:
            raise HTTPException(
                status_code=500,
                detail="Stored GitHub credential could not be decrypted. Please reconnect.",
            ) from exc
        return token, conn_row

    # ------------------------------------------------------------------
    # Health & Runtime
    # ------------------------------------------------------------------

    @api.get("/health")
    def health(request: Request) -> dict[str, Any]:
        principal = _resolve_principal(request, require_auth=False)
        is_admin = principal is not None and principal.get("role") == "admin"
        _, llm_mode, base_url, model = _resolve_llm()
        llm_ready = True if llm_mode in {"mock", "custom"} else _probe_llm_ready(base_url)
        payload: dict[str, Any] = {
            "status": "ok",
            "version": __version__,
            "verifier_mode": "deterministic",
            "llm_mode": llm_mode,
            "llm_ready": llm_ready,
            "llm_model": model,
        }
        if is_admin:
            payload["llm_base_url"] = base_url
            payload["db_journal_mode"] = store.journal_mode()
        return payload

    @api.get("/api/v1/runtime")
    def runtime_info(request: Request) -> dict[str, Any]:
        principal = _resolve_principal(request, require_auth=False)
        is_admin = principal is not None and principal.get("role") == "admin"
        _, llm_mode, base_url, model = _resolve_llm()
        if base_url:
            probe_ready, available_models = _probe_available_models(base_url)
            loaded_models = _probe_loaded_models(base_url) if probe_ready else []
        else:
            probe_ready, available_models = False, []
            loaded_models = []
        llm_ready = True if llm_mode in {"mock", "custom"} else probe_ready
        gpu = _probe_gpu()
        payload: dict[str, Any] = {
            "status": "ok",
            "llm_mode": llm_mode,
            "llm_ready": llm_ready,
            "ollama_available": probe_ready,
            "llm_model": model,
            "risk_model": resolve_risk_model(),
            "keep_alive": resolve_keep_alive(),
            "loaded_models": loaded_models,
            "default_mock_llm": llm_mode == "mock",
            "available_models": available_models,
            "gpu": gpu,
            "version": __version__,
        }
        if is_admin:
            payload["llm_base_url"] = base_url
            payload["db_journal_mode"] = store.journal_mode()
        return payload

    @api.post("/api/v1/runtime/unload")
    def runtime_unload(request: Request) -> dict[str, Any]:
        _resolve_principal(
            request,
            require_auth=True,
            require_admin=True,
            verify_csrf=True,
            required_scopes=("admin",),
            allow_wildcard_scope=False,
        )
        _, _, base_url, llm_model = _resolve_llm()
        effective_base = base_url or os.getenv("VERISPEC_LLM_BASE_URL", "http://localhost:11434")
        candidates: list[str] = []
        seen: set[str] = set()
        for name in (
            *_probe_loaded_models(effective_base),
            llm_model,
            resolve_risk_model(),
        ):
            cleaned = (name or "").strip()
            if not cleaned or cleaned in {"deterministic-mock", "custom"} or cleaned in seen:
                continue
            seen.add(cleaned)
            candidates.append(cleaned)
        unloaded = _unload_ollama_models(effective_base, candidates)
        return {
            "unloaded": unloaded,
            "gpu": _probe_gpu(ttl_seconds=2.0),
        }

    # ------------------------------------------------------------------
    # Auth Endpoints
    # ------------------------------------------------------------------

    @api.post("/api/v1/auth/register")
    def auth_register(req: RegisterRequest, request: Request, response: Response) -> dict[str, Any]:
        if not _is_truthy(os.getenv("VERISPEC_ALLOW_REGISTRATION"), default=True):
            raise HTTPException(
                status_code=403,
                detail="Public registration is disabled on this server.",
            )
        ip = get_client_ip(request)
        email = req.email.strip().lower()
        if "@" not in email or "." not in email.split("@", 1)[-1]:
            raise HTTPException(status_code=400, detail="Please provide a valid email address.")
        ok_pw, pw_err = validate_password_policy(req.password)
        if not ok_pw:
            raise HTTPException(status_code=400, detail=pw_err or "Invalid password.")

        if "VERISPEC_BOOTSTRAP_FIRST_ADMIN" in os.environ:
            allow_first_admin = _is_truthy(os.environ["VERISPEC_BOOTSTRAP_FIRST_ADMIN"], default=False)
        else:
            has_admin_email = bool(os.getenv("VERISPEC_ADMIN_EMAIL", "").strip())
            allow_first_admin = (not _is_production()) and (not has_admin_email)

        raw_session = generate_token()
        csrf_token = generate_token()
        try:
            created = store.register_user_atomic(
                email=email,
                display_name=req.display_name,
                password_hash=hash_password(req.password),
                org_name=req.org_name,
                force_role=None if allow_first_admin else "reviewer",
                token_hash=hash_token(raw_session),
                csrf_token=csrf_token,
                ip_address=ip,
                user_agent=request.headers.get("user-agent"),
            )
        except DuplicateEmailError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        _set_auth_cookies(response, raw_session, csrf_token)
        return {
            "user": _format_user_public(created),
            "csrf_token": csrf_token,
            "session_id": created["session_id"],
        }

    @api.post("/api/v1/auth/login")
    def auth_login(req: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
        ip = get_client_ip(request)
        email = req.email.strip().lower()
        user = store.get_user_by_email(email)
        if user is None:
            dummy_verify_password(req.password)
            store.record_security_event(
                action="auth.login",
                status="denied",
                actor_email=email,
                ip_address=ip,
                detail="Unknown email",
            )
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        if not verify_password(req.password, user["password_hash"]):
            store.record_security_event(
                action="auth.login",
                status="denied",
                org_id=user.get("org_id"),
                user_id=user["user_id"],
                actor_email=email,
                ip_address=ip,
                detail="Invalid password",
            )
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        if not user.get("is_active"):
            store.record_security_event(
                action="auth.login",
                status="denied",
                org_id=user.get("org_id"),
                user_id=user["user_id"],
                actor_email=email,
                ip_address=ip,
                detail="Account deactivated",
            )
            raise HTTPException(status_code=403, detail="Account is deactivated.")

        raw_session = generate_token()
        csrf_token = generate_token()
        sess = store.create_session(
            user_id=user["user_id"],
            org_id=user["org_id"],
            token_hash=hash_token(raw_session),
            csrf_token=csrf_token,
            ip_address=ip,
            user_agent=request.headers.get("user-agent"),
        )
        store.record_security_event(
            action="auth.login",
            status="success",
            org_id=user.get("org_id"),
            user_id=user["user_id"],
            actor_email=email,
            resource_type="session",
            resource_id=sess["session_id"],
            ip_address=ip,
        )
        _set_auth_cookies(response, raw_session, csrf_token)
        return {
            "user": _format_user_public(user),
            "csrf_token": csrf_token,
            "session_id": sess["session_id"],
        }

    @api.post("/api/v1/auth/logout")
    def auth_logout(request: Request, response: Response) -> dict[str, Any]:
        principal = _resolve_principal(request, require_auth=False, verify_csrf=True)
        if principal is not None and principal.get("auth_type") == "session":
            store.revoke_session(principal["session_id"], user_id=principal["user_id"])
            store.record_security_event(
                action="auth.logout",
                status="success",
                org_id=principal.get("org_id"),
                user_id=principal["user_id"],
                actor_email=principal.get("email"),
                resource_type="session",
                resource_id=principal["session_id"],
                ip_address=get_client_ip(request),
            )
        _clear_auth_cookies(response)
        return {"ok": True}

    @api.get("/api/v1/auth/me")
    def auth_me(request: Request) -> dict[str, Any]:
        principal = _resolve_principal(request, require_auth=False)
        if principal is None:
            oauth_configured = bool(
                os.getenv("VERISPEC_GITHUB_CLIENT_ID", "").strip()
                and os.getenv("VERISPEC_GITHUB_CLIENT_SECRET", "").strip()
            )
            return {
                "authenticated": False,
                "user": None,
                "csrf_token": None,
                "demo_sandbox": True,
                "oauth_configured": oauth_configured,
            }
        return {
            "authenticated": True,
            "user": _format_user_public(principal),
            "auth_type": principal.get("auth_type"),
            "csrf_token": principal.get("csrf_token"),
            "session_id": principal.get("session_id"),
        }

    # ------------------------------------------------------------------
    # Account Management Endpoints
    # ------------------------------------------------------------------

    @api.get("/api/v1/account/sessions")
    def account_list_sessions(request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=True,
            required_scopes=("read", "account"),
        )
        assert principal is not None
        sessions = store.list_user_sessions(principal["user_id"])
        current_id = principal.get("session_id")
        for s in sessions:
            s["is_current"] = s["session_id"] == current_id
        return {"sessions": sessions}

    @api.delete("/api/v1/account/sessions/{session_id}")
    def account_revoke_session(session_id: str, request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=True,
            verify_csrf=True,
            required_scopes=("account", "admin"),
            allow_wildcard_scope=False,
        )
        assert principal is not None
        revoked = store.revoke_session(session_id, user_id=principal["user_id"])
        if not revoked:
            raise HTTPException(status_code=404, detail="Session not found.")
        store.record_security_event(
            action="account.session_revoke",
            status="success",
            org_id=principal.get("org_id"),
            user_id=principal["user_id"],
            actor_email=principal.get("email"),
            resource_type="session",
            resource_id=session_id,
            ip_address=get_client_ip(request),
        )
        return {"ok": True, "session_id": session_id}

    @api.get("/api/v1/account/api-keys")
    def account_list_api_keys(request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=True,
            required_scopes=("read", "account"),
        )
        assert principal is not None
        return {"api_keys": store.list_api_keys(principal["user_id"])}

    @api.post("/api/v1/account/api-keys")
    def account_create_api_key(req: CreateAPIKeyRequest, request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=True,
            verify_csrf=True,
            required_scopes=("account", "admin"),
            allow_wildcard_scope=False,
        )
        assert principal is not None
        if principal.get("auth_type") != "session":
            raise HTTPException(
                status_code=403,
                detail="API keys can only be created via an interactive session.",
            )
        if req.scopes is not None:
            deduped: list[str] = []
            seen_scopes: set[str] = set()
            for raw_scope in req.scopes:
                cleaned = str(raw_scope).strip()
                if cleaned not in _ALLOWED_API_KEY_SCOPES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Invalid API key scope: '{cleaned}'. Allowed: {sorted(_ALLOWED_API_KEY_SCOPES)}.",
                    )
                if cleaned not in seen_scopes:
                    seen_scopes.add(cleaned)
                    deduped.append(cleaned)
            if not deduped:
                raise HTTPException(status_code=400, detail="At least one valid scope is required.")
            if len(deduped) > _MAX_API_KEY_SCOPES:
                raise HTTPException(
                    status_code=400,
                    detail=f"At most {_MAX_API_KEY_SCOPES} unique scopes are allowed.",
                )
            if "admin" in seen_scopes and principal.get("role") != "admin":
                raise HTTPException(
                    status_code=403,
                    detail="Admin privileges required to create an admin-scoped API key.",
                )
            scopes = deduped
        else:
            scopes = ["read", "verify", "github"]

        raw_key = generate_token(prefix="vs_live_")
        key_prefix = raw_key[:14]
        created = store.create_api_key(
            user_id=principal["user_id"],
            org_id=principal["org_id"],
            name=req.name,
            key_prefix=key_prefix,
            key_hash=hash_token(raw_key),
            scopes=scopes,
        )
        store.record_security_event(
            action="account.api_key_create",
            status="success",
            org_id=principal.get("org_id"),
            user_id=principal["user_id"],
            actor_email=principal.get("email"),
            resource_type="api_key",
            resource_id=created["key_id"],
            ip_address=get_client_ip(request),
            detail=f"name={created['name']}",
        )
        return {**created, "api_key": raw_key}

    @api.delete("/api/v1/account/api-keys/{key_id}")
    def account_revoke_api_key(key_id: str, request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=True,
            verify_csrf=True,
            required_scopes=("account", "admin"),
            allow_wildcard_scope=False,
        )
        assert principal is not None
        revoked = store.revoke_api_key(key_id, principal["user_id"])
        if not revoked:
            raise HTTPException(status_code=404, detail="API key not found.")
        store.record_security_event(
            action="account.api_key_revoke",
            status="success",
            org_id=principal.get("org_id"),
            user_id=principal["user_id"],
            actor_email=principal.get("email"),
            resource_type="api_key",
            resource_id=key_id,
            ip_address=get_client_ip(request),
        )
        return {"ok": True, "key_id": key_id}

    @api.patch("/api/v1/account/profile")
    def account_update_profile(req: ProfileUpdateRequest, request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=True,
            verify_csrf=True,
            required_scopes=("account", "admin"),
            allow_wildcard_scope=False,
        )
        assert principal is not None
        updated = store.update_user_profile(principal["user_id"], req.display_name)
        if updated is None:
            raise HTTPException(status_code=404, detail="User not found.")
        return {"user": _format_user_public(updated)}

    # ------------------------------------------------------------------
    # GitHub Vault, OAuth, Dropdown & Direct Fetch Endpoints
    # ------------------------------------------------------------------

    @api.get("/api/v1/github/status")
    def github_status(request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=False,
            required_scopes=("github", "read"),
        )
        oauth_configured = bool(
            os.getenv("VERISPEC_GITHUB_CLIENT_ID", "").strip()
            and os.getenv("VERISPEC_GITHUB_CLIENT_SECRET", "").strip()
        )
        if principal is None:
            return {
                "connected": False,
                "oauth_configured": oauth_configured,
                "github_login": None,
                "auth_method": None,
                "token_masked": None,
                "scopes": [],
            }
        conn_row = store.get_github_connection(principal["user_id"])
        if conn_row is None:
            return {
                "connected": False,
                "oauth_configured": oauth_configured,
                "github_login": None,
                "auth_method": None,
                "token_masked": None,
                "scopes": [],
            }
        return {
            "connected": True,
            "oauth_configured": oauth_configured,
            "github_login": conn_row["github_login"],
            "github_name": conn_row["github_name"],
            "avatar_url": conn_row["avatar_url"],
            "auth_method": conn_row["auth_method"],
            "token_masked": conn_row["token_masked"],
            "scopes": conn_row["scopes"],
            "connected_at": conn_row["connected_at"],
            "updated_at": conn_row["updated_at"],
        }

    @api.post("/api/v1/github/connect/pat")
    def github_connect_pat(req: GitHubPATConnectRequest, request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=True,
            verify_csrf=True,
            required_scopes=("account", "admin"),
            allow_wildcard_scope=False,
        )
        assert principal is not None
        raw_token = req.token.strip()
        try:
            info = gh_client.verify_token(raw_token)
        except GitHubAPIError as exc:
            store.record_security_event(
                action="github.connect_pat",
                status="denied",
                org_id=principal.get("org_id"),
                user_id=principal["user_id"],
                actor_email=principal.get("email"),
                ip_address=get_client_ip(request),
                detail=exc.message,
            )
            raise HTTPException(status_code=exc.status_code if exc.status_code in {401, 403} else 502, detail=exc.message) from exc

        aad = SecretVault.build_aad(principal["user_id"], principal["org_id"], "github_token")
        ct_b64, nonce_b64 = vault.encrypt_secret(raw_token, aad)
        masked = SecretVault.mask_token(raw_token)
        saved = store.upsert_github_connection(
            user_id=principal["user_id"],
            org_id=principal["org_id"],
            github_login=info["login"],
            github_name=info["name"],
            avatar_url=info["avatar_url"] or "",
            auth_method="pat",
            token_ciphertext=ct_b64,
            token_nonce=nonce_b64,
            token_masked=masked,
            scopes=info["scopes"],
        )
        store.record_security_event(
            action="github.connect_pat",
            status="success",
            org_id=principal.get("org_id"),
            user_id=principal["user_id"],
            actor_email=principal.get("email"),
            resource_type="github_connection",
            resource_id=info["login"],
            ip_address=get_client_ip(request),
        )
        return saved

    @api.delete("/api/v1/github/disconnect")
    def github_disconnect(request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=True,
            verify_csrf=True,
            required_scopes=("account", "admin"),
            allow_wildcard_scope=False,
        )
        assert principal is not None
        deleted = store.delete_github_connection(principal["user_id"])
        store.record_security_event(
            action="github.disconnect",
            status="success",
            org_id=principal.get("org_id"),
            user_id=principal["user_id"],
            actor_email=principal.get("email"),
            ip_address=get_client_ip(request),
            detail=f"deleted={deleted}",
        )
        return {"ok": True, "disconnected": deleted}

    @api.get("/api/v1/github/oauth/start")
    def github_oauth_start(request: Request) -> RedirectResponse:
        principal = _resolve_principal(
            request,
            require_auth=True,
            required_scopes=("account", "admin"),
            allow_wildcard_scope=False,
        )
        assert principal is not None
        client_id = os.getenv("VERISPEC_GITHUB_CLIENT_ID", "").strip()
        client_secret = os.getenv("VERISPEC_GITHUB_CLIENT_SECRET", "").strip()
        if not client_id or not client_secret:
            raise HTTPException(
                status_code=503,
                detail="GitHub OAuth is not configured on this server. Connect using a Personal Access Token.",
            )
        nonce = secrets.token_urlsafe(16)
        sig = vault.hmac_sign(f"oauth:{principal['user_id']}:{nonce}".encode("utf-8"))[:32]
        state = f"{nonce}.{sig}"
        redirect_uri = _oauth_redirect_uri(request)
        params = urlencode(
            {
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "scope": "repo read:user",
                "state": state,
            }
        )
        resp = RedirectResponse(url=f"https://github.com/login/oauth/authorize?{params}", status_code=302)
        resp.set_cookie(
            key=_OAUTH_STATE_COOKIE_NAME,
            value=state,
            httponly=True,
            samesite="lax",
            secure=_cookie_secure_flag(),
            max_age=600,
            path="/",
        )
        return resp

    @api.get("/api/v1/github/oauth/callback", name="github_oauth_callback")
    def github_oauth_callback(
        request: Request,
        code: str = Query(default=""),
        state: str = Query(default=""),
    ) -> Response:
        principal = _resolve_principal(
            request,
            require_auth=True,
            required_scopes=("account", "admin"),
            allow_wildcard_scope=False,
        )
        assert principal is not None

        def _oauth_error(status_code: int, detail: str) -> JSONResponse:
            err_resp = JSONResponse(status_code=status_code, content={"detail": detail})
            err_resp.delete_cookie(
                key=_OAUTH_STATE_COOKIE_NAME,
                path="/",
                httponly=True,
                samesite="lax",
                secure=_cookie_secure_flag(),
            )
            return err_resp

        expected_state = request.cookies.get(_OAUTH_STATE_COOKIE_NAME, "")
        if not expected_state or not state or not hmac.compare_digest(expected_state, state):
            return _oauth_error(400, "Invalid or expired OAuth state parameter.")
        parts = state.split(".", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            return _oauth_error(400, "Malformed OAuth state parameter.")
        expected_sig = vault.hmac_sign(
            f"oauth:{principal['user_id']}:{parts[0]}".encode("utf-8")
        )[:32]
        if not hmac.compare_digest(parts[1], expected_sig):
            return _oauth_error(400, "OAuth state does not match authenticated session.")
        if not code:
            return _oauth_error(400, "Missing OAuth authorization code.")

        client_id = os.getenv("VERISPEC_GITHUB_CLIENT_ID", "").strip()
        client_secret = os.getenv("VERISPEC_GITHUB_CLIENT_SECRET", "").strip()
        if not client_id or not client_secret:
            return _oauth_error(503, "GitHub OAuth is not configured.")

        try:
            redirect_uri = _oauth_redirect_uri(request)
            access_token = gh_client.exchange_oauth_code(code, client_id, client_secret, redirect_uri)
            info = gh_client.verify_token(access_token)
        except HTTPException as exc:
            return _oauth_error(exc.status_code, str(exc.detail))
        except GitHubAPIError as exc:
            return _oauth_error(502, exc.message)

        aad = SecretVault.build_aad(principal["user_id"], principal["org_id"], "github_token")
        ct_b64, nonce_b64 = vault.encrypt_secret(access_token, aad)
        store.upsert_github_connection(
            user_id=principal["user_id"],
            org_id=principal["org_id"],
            github_login=info["login"],
            github_name=info["name"],
            avatar_url=info["avatar_url"] or "",
            auth_method="oauth",
            token_ciphertext=ct_b64,
            token_nonce=nonce_b64,
            token_masked=SecretVault.mask_token(access_token),
            scopes=info["scopes"],
        )
        store.record_security_event(
            action="github.connect_oauth",
            status="success",
            org_id=principal.get("org_id"),
            user_id=principal["user_id"],
            actor_email=principal.get("email"),
            resource_type="github_connection",
            resource_id=info["login"],
            ip_address=get_client_ip(request),
        )
        resp = RedirectResponse(url="/?github=connected", status_code=302)
        resp.delete_cookie(
            key=_OAUTH_STATE_COOKIE_NAME,
            path="/",
            httponly=True,
            samesite="lax",
            secure=_cookie_secure_flag(),
        )
        return resp

    @api.get("/api/v1/github/repos")
    def github_list_repos(
        request: Request,
        search: str = Query(default="", max_length=120),
        per_page: int = Query(default=100, ge=1, le=100),
    ) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=True,
            required_scopes=("github",),
        )
        assert principal is not None
        token, conn_row = _get_decrypted_github_token(principal)
        if not token or conn_row is None:
            raise HTTPException(status_code=400, detail="GitHub account is not connected.")
        try:
            repos = gh_client.list_user_repos(token, search=search, per_page=per_page)
        except GitHubAPIError as exc:
            raise HTTPException(status_code=exc.status_code if exc.status_code in {401, 403, 404} else 502, detail=exc.message) from exc
        return {
            "count": len(repos),
            "github_login": conn_row["github_login"],
            "repos": repos,
        }

    @api.get("/api/v1/github/repos/{owner}/{repo}/refs")
    def github_list_refs(owner: str, repo: str, request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=False,
            required_scopes=("github",),
        )
        try:
            safe_owner, safe_repo = parse_github_repo_input(f"{owner}/{repo}")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        token = None
        if principal is not None:
            token, _ = _get_decrypted_github_token(principal)
        try:
            return gh_client.list_repo_refs(safe_owner, safe_repo, token=token)
        except GitHubAPIError as exc:
            raise HTTPException(status_code=exc.status_code if exc.status_code in {401, 403, 404} else 502, detail=exc.message) from exc

    @api.post("/api/v1/github/fetch-repo")
    def github_fetch_repo(req: GitHubFetchRepoRequest, request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=False,
            verify_csrf=True,
            required_scopes=("github",),
        )
        try:
            owner, repo = parse_github_repo_input(req.repo)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        token = None
        if principal is not None:
            token, _ = _get_decrypted_github_token(principal)
        try:
            fetched = gh_client.fetch_repo_bundle(
                owner,
                repo,
                ref=req.ref,
                pr_number=req.pr_number,
                token=token,
                max_python_files=req.max_python_files,
            )
        except GitHubAPIError as exc:
            raise HTTPException(status_code=exc.status_code if exc.status_code in {401, 403, 404} else 502, detail=exc.message) from exc

        if principal is not None:
            store.record_security_event(
                action="github.fetch_repo",
                status="success",
                org_id=principal.get("org_id"),
                user_id=principal["user_id"],
                actor_email=principal.get("email"),
                resource_type="github_repo",
                resource_id=f"{owner}/{repo}",
                ip_address=get_client_ip(request),
                detail=f"ref={fetched['stats']['ref']} pr={req.pr_number}",
            )
        return {
            "bundle": fetched["bundle"].model_dump(mode="json"),
            "stats": fetched["stats"],
            "pr_meta": fetched["pr_meta"],
        }

    # ------------------------------------------------------------------
    # Admin Console Endpoints (role == 'admin' ONLY)
    # ------------------------------------------------------------------

    @api.get("/api/v1/admin/overview")
    def admin_overview(request: Request) -> dict[str, Any]:
        _resolve_principal(
            request,
            require_auth=True,
            require_admin=True,
            required_scopes=("admin",),
            allow_wildcard_scope=False,
        )
        return store.get_admin_overview()

    @api.get("/api/v1/admin/users")
    def admin_list_users(request: Request) -> dict[str, Any]:
        _resolve_principal(
            request,
            require_auth=True,
            require_admin=True,
            required_scopes=("admin",),
            allow_wildcard_scope=False,
        )
        users = store.list_all_users()
        return {"count": len(users), "users": users}

    @api.patch("/api/v1/admin/users/{user_id}")
    def admin_update_user(user_id: str, req: AdminUserUpdateRequest, request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=True,
            require_admin=True,
            verify_csrf=True,
            required_scopes=("admin",),
            allow_wildcard_scope=False,
        )
        assert principal is not None
        try:
            updated = store.admin_update_user_atomic(
                target_user_id=user_id,
                actor_user_id=principal["user_id"],
                actor_email=principal["email"],
                role=req.role,
                is_active=req.is_active,
                ip_address=get_client_ip(request),
            )
        except LastAdminError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail="User not found.")
        return {"user": _format_user_public(updated)}

    @api.get("/api/v1/admin/audit-logs")
    def admin_audit_logs(
        request: Request,
        action: str | None = Query(default=None),
        status: str | None = Query(default=None),
        user_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        _resolve_principal(
            request,
            require_auth=True,
            require_admin=True,
            required_scopes=("admin",),
            allow_wildcard_scope=False,
        )
        logs = store.list_security_audit_logs(
            action=action,
            status=status,
            user_id=user_id,
            limit=limit,
        )
        return {"count": len(logs), "logs": logs}

    @api.get("/api/v1/admin/security-posture")
    def admin_security_posture(request: Request) -> dict[str, Any]:
        _resolve_principal(
            request,
            require_auth=True,
            require_admin=True,
            required_scopes=("admin",),
            allow_wildcard_scope=False,
        )
        recent_injection_events = store.list_security_audit_logs(
            action="security.prompt_injection_detected",
            limit=500,
        )
        return {
            "db_journal_mode": store.journal_mode(),
            "vault_cipher": "AES-256-GCM",
            "vault_key_source": vault.key_source,
            "password_hash": f"scrypt (n={_SCRYPT_N}, r=8, p=1)",
            "rate_limit_enabled": rate_limiter.enabled,
            "trust_proxy": api.state.trust_proxy,
            "proxy_mode": api.state.proxy_mode,
            "rate_limit_buckets": rate_limiter.limits_summary(),
            "cookie_secure": _cookie_secure_flag(),
            "csp_enabled": True,
            "body_limit_bytes": _MAX_REQUEST_BODY_BYTES,
            "allowed_scan_roots_count": len(scan_roots),
            "github_oauth_configured": bool(
                os.getenv("VERISPEC_GITHUB_CLIENT_ID", "").strip()
                and os.getenv("VERISPEC_GITHUB_CLIENT_SECRET", "").strip()
            ),
            "prompt_injection_guard": {
                "enabled": True,
                "detail": (
                    "OWASP LLM01 nonce-isolated envelopes, BiDi/token sanitizer, "
                    "failing-claim lock & output policy guard"
                ),
                "recent_blocked_count": len(recent_injection_events),
            },
        }

    @api.get("/api/v1/admin/runs/{run_id}")
    def admin_get_run(run_id: str, request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=True,
            require_admin=True,
            required_scopes=("admin",),
            allow_wildcard_scope=False,
        )
        assert principal is not None
        record = store.get_run(run_id, is_admin=True)
        if record is None:
            store.record_security_event(
                action="admin.inspect_run",
                status="denied",
                org_id=principal.get("org_id"),
                user_id=principal["user_id"],
                actor_email=principal.get("email"),
                resource_type="run",
                resource_id=run_id,
                ip_address=get_client_ip(request),
                detail="Run not found",
            )
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        store.record_security_event(
            action="admin.inspect_run",
            status="success",
            org_id=principal.get("org_id"),
            user_id=principal["user_id"],
            actor_email=principal.get("email"),
            resource_type="run",
            resource_id=run_id,
            ip_address=get_client_ip(request),
            detail=f"target_org_id={record.get('org_id')}",
        )
        return record

    # ------------------------------------------------------------------
    # Verification, CEGIS & Run History (Tenant Row-Level Isolation)
    # ------------------------------------------------------------------

    @api.post("/api/v1/verify", response_model=VerifyResponse)
    def verify_claims(req: VerifyRequest, request: Request) -> VerifyResponse:
        principal = _resolve_principal(
            request,
            require_auth=False,
            verify_csrf=True,
            required_scopes=("verify",),
        )
        injection_alerts = scan_bundle_and_claims_for_injection(req.bundle, req.claims)
        if injection_alerts:
            _record_prompt_injection_audit(
                store,
                repo_id=req.bundle.repo_id,
                alerts=injection_alerts,
                blocked=True,
                principal=principal,
                ip_address=get_client_ip(request),
            )
        graph = GroundTruthGraph(req.bundle)
        slicer = ContextConeSlicer(graph)
        verifier = StrictClaimVerifier(graph)

        sliced = slicer.slice_for_claims(req.claims, max_hops=req.max_hops)
        verification = verifier.verify(req.claims)
        run_id, created_at = store.record_verification(
            repo_id=req.bundle.repo_id,
            verification=verification,
            sliced_context=sliced,
            bundle=req.bundle.model_dump(mode="json") if principal is not None else None,
            original_claims=(
                [c.model_dump(mode="json") for c in req.claims] if principal is not None else None
            ),
            user_id=principal["user_id"] if principal else None,
            org_id=principal["org_id"] if principal else None,
        )
        return VerifyResponse(
            run_id=run_id,
            verification=verification,
            sliced_context=sliced,
            created_at=created_at,
        )

    @api.post("/api/v1/risk-overview", response_model=RiskOverviewResponse)
    def risk_overview(req: RiskOverviewRequest, request: Request) -> RiskOverviewResponse:
        principal = _resolve_principal(
            request,
            require_auth=False,
            verify_csrf=True,
            required_scopes=("verify",),
        )
        _enforce_llm_override_access(
            principal,
            use_mock=req.use_mock,
            model_override=req.model,
        )
        injected_client = llm_client if req.use_mock is not True else None
        overview = generate_risk_overview(req, llm_client=injected_client)
        if overview.prompt_injection_alerts or overview.prompt_injection_blocked:
            _record_prompt_injection_audit(
                store,
                repo_id=req.bundle.repo_id,
                alerts=overview.prompt_injection_alerts,
                blocked=overview.prompt_injection_blocked,
                principal=principal,
                ip_address=get_client_ip(request),
            )
        return overview

    @api.post("/api/v1/cegis", response_model=CEGISResponse)
    def run_cegis(req: CEGISRequest, request: Request) -> CEGISResponse:
        principal = _resolve_principal(
            request,
            require_auth=False,
            verify_csrf=True,
            required_scopes=("verify",),
        )
        _enforce_llm_override_access(
            principal,
            use_mock=req.use_mock_llm,
            model_override=req.model_override,
        )
        injection_alerts = scan_bundle_and_claims_for_injection(req.bundle, req.claims)
        if injection_alerts:
            _record_prompt_injection_audit(
                store,
                repo_id=req.bundle.repo_id,
                alerts=injection_alerts,
                blocked=True,
                principal=principal,
                ip_address=get_client_ip(request),
            )
        client, llm_mode, _, llm_model = _resolve_llm(
            use_mock_override=req.use_mock_llm,
            model_override=req.model_override,
        )
        graph = GroundTruthGraph(req.bundle)
        slicer = ContextConeSlicer(graph)
        verifier = StrictClaimVerifier(graph)

        sliced = slicer.slice_for_claims(req.claims, max_hops=req.max_hops)
        loop = CEGISRepairLoop(
            verifier=verifier,
            slicer=slicer,
            llm=client,
            max_rounds=req.max_rounds,
        )
        try:
            result = loop.run(req.claims)
        except (httpx.HTTPError, ValueError) as exc:
            sanitized = _sanitize_error_detail(
                exc,
                f"LLM backend unavailable or returned invalid JSON ({llm_model}).",
            )
            detail = (
                sanitized
                if llm_model in sanitized
                else f"LLM backend unavailable or returned invalid JSON ({llm_model}): {sanitized}"
            )
            raise HTTPException(status_code=503, detail=detail) from exc
        if result.was_tainted:
            _record_prompt_injection_audit(
                store,
                repo_id=req.bundle.repo_id,
                alerts=[
                    PromptInjectionAlert(
                        rule_id="CEGIS_OUTPUT_TAINTED",
                        severity="HIGH",
                        source_location="cegis:repair_output",
                        matched_preview="Sanitized tainted field or dropped disallowed attribute key in CEGIS repair output.",
                    )
                ],
                blocked=True,
                principal=principal,
                ip_address=get_client_ip(request),
            )
        run_id, created_at = store.record_cegis(
            repo_id=req.bundle.repo_id,
            result=result,
            sliced_context=sliced,
            llm_mode=llm_mode,
            bundle=req.bundle.model_dump(mode="json") if principal is not None else None,
            original_claims=(
                [c.model_dump(mode="json") for c in req.claims] if principal is not None else None
            ),
            user_id=principal["user_id"] if principal else None,
            org_id=principal["org_id"] if principal else None,
        )
        return CEGISResponse(
            run_id=run_id,
            result=result,
            sliced_context=sliced,
            llm_mode=llm_mode,
            llm_model=llm_model,
            created_at=created_at,
        )

    @api.post("/api/v1/cegis/stream")
    def stream_cegis(req: CEGISRequest, request: Request) -> StreamingResponse:
        principal = _resolve_principal(
            request,
            require_auth=False,
            verify_csrf=True,
            required_scopes=("verify",),
        )
        _enforce_llm_override_access(
            principal,
            use_mock=req.use_mock_llm,
            model_override=req.model_override,
        )
        injection_alerts = scan_bundle_and_claims_for_injection(req.bundle, req.claims)
        if injection_alerts:
            _record_prompt_injection_audit(
                store,
                repo_id=req.bundle.repo_id,
                alerts=injection_alerts,
                blocked=True,
                principal=principal,
                ip_address=get_client_ip(request),
            )
        client, llm_mode, _, llm_model = _resolve_llm(
            use_mock_override=req.use_mock_llm,
            model_override=req.model_override,
        )
        return StreamingResponse(
            _iter_cegis_events(
                req=req,
                llm_client=client,
                llm_mode=llm_mode,
                llm_model=llm_model,
                store=store,
                user_id=principal["user_id"] if principal else None,
                org_id=principal["org_id"] if principal else None,
                actor_email=principal.get("email") if principal else None,
                ip_address=get_client_ip(request),
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @api.get("/api/v1/runs")
    def list_runs(
        request: Request,
        repo_id: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=False,
            required_scopes=("read",),
        )
        if principal is None:
            runs = store.list_runs(repo_id=repo_id, limit=limit, demo_only=True)
        else:
            runs = store.list_runs(
                repo_id=repo_id,
                limit=limit,
                org_id=principal["org_id"],
            )
        return {"count": len(runs), "runs": runs}

    @api.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str, request: Request) -> dict[str, Any]:
        principal = _resolve_principal(
            request,
            require_auth=False,
            required_scopes=("read",),
        )
        if principal is None:
            record = store.get_run(run_id, demo_only=True)
        else:
            record = store.get_run(
                run_id,
                org_id=principal["org_id"],
                is_admin=False,
            )
        if record is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return record

    @api.get("/api/v1/bench/summary")
    def bench_summary() -> dict[str, Any]:
        rdir: Path = api.state.results_dir

        def _load_json(filename: str) -> dict[str, Any] | list[Any] | None:
            path = rdir / filename
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

        def _load_text(filename: str) -> str | None:
            path = rdir / filename
            return path.read_text(encoding="utf-8") if path.is_file() else None

        colab_table_path = rdir / "colab_eval_table.md"
        colab_eval_table_md = (
            colab_table_path.read_text(encoding="utf-8")
            if colab_table_path.is_file()
            else None
        )
        return {
            "zero_gpu_bench": _load_json("zero_gpu_bench.json"),
            "colab_eval_summary": _load_json("colab_eval_summary.json"),
            "gpu_validation": _load_json("gpu_validation.json"),
            "colab_eval_table_md": colab_eval_table_md,
            "ood_human_eval": _load_json("ood_human_eval.json"),
            "blindspot_audit": _load_json("blindspot_audit.json"),
            "ood_baseline_base_gemma4": _load_json("ood_baseline_base_gemma4_e4b_ctx8192.json"),
            "ood_baseline_gemma3": _load_json("ood_baseline_gemma3_4b.json"),
            "v21_winner": _load_json("v21/v21_winner.json"),
            "v21_local_q4km": _load_json("v21/eval_v21_sft_local_q4km_n24.json"),
            "v21_local_antiforget": _load_json("v21/antiforget_v21_sft_local_q4km.json"),
            "v21_local_sft_guards_q4km": _load_json("v21/eval_v21_sft_guards_local_q4km_n24.json"),
            "v21_local_dpo_guards_q4km": _load_json("v21/eval_v21_dpo_guards_local_q4km_n24.json"),
            "v21_local_dpo_antiforget": _load_json("v21/antiforget_v21_dpo_local_q4km.json"),
            "v21_ablation_md": _load_text("v21/distill_v21_ablation_report.md"),
        }

    @api.get("/api/v1/rules")
    def list_rules() -> dict[str, Any]:
        return {
            "count": len(_RULE_CATALOG),
            "rules": _RULE_CATALOG,
        }

    @api.post("/api/v1/extract")
    def extract_bundle_facts(req: ExtractRequest) -> dict[str, Any]:
        graph = GroundTruthGraph(req.bundle)
        facts = list(graph.facts.values())
        serialized = [_serialize_fact(f) for f in facts]
        summary = {
            "total_facts": len(facts),
            "endpoints": sum(1 for f in facts if f.kind in {"route", "openapi_endpoint"}),
            "auth_guards": sum(1 for f in facts if f.kind in {"auth_guard", "openapi_security"}),
            "db_tables": sum(1 for f in facts if f.kind == "sql_table"),
            "db_indexes": sum(1 for f in facts if f.kind == "sql_index"),
            "symbols": sum(1 for f in facts if f.kind == "python_symbol"),
            "test_metrics": sum(1 for f in facts if f.kind == "pytest_summary"),
        }
        return {
            "repo_id": req.bundle.repo_id,
            "summary": summary,
            "facts": serialized,
        }

    @api.post("/api/v1/parse-pr")
    def parse_pr(req: ParsePRRequest) -> dict[str, Any]:
        claims, notes = _parse_pr_markdown(req.pr_markdown, repo_id=req.repo_id)
        return {
            "claims": [c.model_dump(mode="json") for c in claims],
            "parsed_count": len(claims),
            "notes": notes,
        }

    @api.post("/api/v1/scan-repo")
    def scan_repo(req: ScanRepoRequest, request: Request) -> dict[str, Any]:
        _resolve_principal(
            request,
            require_auth=True,
            require_admin=True,
            verify_csrf=True,
            required_scopes=("admin",),
            allow_wildcard_scope=False,
        )
        bundle, stats = _scan_local_repo(
            req.repo_path,
            max_python_files=req.max_python_files,
            allowed_roots=scan_roots,
        )
        return {
            "bundle": bundle.model_dump(mode="json"),
            "stats": stats,
        }

    index_file = resolved_static / "index.html"
    if resolved_static.is_dir() and index_file.is_file():
        assets_dir = resolved_static / "assets"
        if assets_dir.is_dir():
            api.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa-assets")

        static_root = resolved_static.resolve()

        @api.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            normalized = full_path.lstrip("/")
            if (
                normalized.startswith("api/")
                or normalized in {"api", "health", "docs", "redoc", "openapi.json"}
            ):
                raise HTTPException(status_code=404, detail="Not Found")

            if normalized:
                candidate = (static_root / normalized).resolve()
                if candidate.is_file() and candidate.is_relative_to(static_root):
                    return FileResponse(candidate)

            return FileResponse(
                index_file,
                headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
            )

    return api


app = create_app()
