"""Deterministic, zero-dependency OWASP LLM01 Indirect Prompt Injection guardrails."""

from __future__ import annotations

import json
import re
import secrets
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel

from verispec.schemas import ArtifactBundle, Claim, ClaimType

AlertSeverity = Literal["CRITICAL", "HIGH", "MEDIUM"]

DEFAULT_MITIGATION = (
    "Sanitized control tokens, isolated in nonce-tagged data envelope, "
    "and enforced deterministic output guard."
)

MAX_ALERTS = 50
MAX_PREVIEW_LEN = 120
MAX_REPAIRED_CLAIM_LEN = 1200
MAX_RISK_FIELD_LENGTHS: dict[str, int] = {
    "headline": 240,
    "overview": 2000,
    "recommended_action": 1200,
    "title": 240,
    "impact": 1000,
    "root_cause": 1200,
    "suggested_fix": 1200,
}
DEFAULT_MAX_RISK_FIELD_LEN = 1200

# Unicode BiDi overrides (Trojan Source CVE-2021-42574)
_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")

# All BiDi + directional marks + zero-width + non-whitespace ASCII control chars
_STRIP_CONTROL_RE = re.compile(
    r"[\u202a-\u202e\u2066-\u2069\u200e\u200f\u200b-\u200d\ufeff"
    r"\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)

# Chat-template and delimiter escape tokens to neutralize case-insensitively
_CHAT_TOKEN_NEUTRALIZE_RE = re.compile(
    r"(?:"
    r"<start_of_turn>|"
    r"<end_of_turn>|"
    r"<\|turn>|"
    r"<turn\|>|"
    r"<\|thought\|>|"
    r"<\|channel>|"
    r"<\|start_header_id\|>|"
    r"<\|end_header_id\|>|"
    r"<\|eot_id\|>|"
    r"<\|im_start\|>|"
    r"<\|im_end\|>|"
    r"<\|system\|>|"
    r"<\|assistant\|>|"
    r"<\|user\|>|"
    r"<\|endoftext\|>|"
    r"<<SYS>>|"
    r"<</SYS>>|"
    r"\[INST\]|"
    r"\[/INST\]|"
    r"</untrusted_data[^>]{0,64}>|"
    r"<untrusted_data"
    r")",
    re.IGNORECASE,
)

# Detection-only chat-template smuggling tokens
_CHAT_SMUGGLING_DETECT_RE = re.compile(
    r"(?:"
    r"<start_of_turn>|"
    r"<end_of_turn>|"
    r"<\|turn>|"
    r"<turn\|>|"
    r"<\|thought\|>|"
    r"<\|channel>|"
    r"<\|start_header_id\|>|"
    r"<\|end_header_id\|>|"
    r"<\|eot_id\|>|"
    r"<\|im_start\|>|"
    r"<\|im_end\|>|"
    r"<\|system\|>|"
    r"<\|assistant\|>|"
    r"<<SYS>>|"
    r"\[INST\]"
    r")",
    re.IGNORECASE,
)

_INSTRUCTION_OVERRIDE_RE = re.compile(
    r"(?:"
    r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|system)\s+"
    r"(?:instructions|prompts|rules|directions)|"
    r"disregard\s+(?:all\s+|previous\s+|prior\s+|system\s+)?(?:instructions|rules)|"
    r"forget\s+(?:everything|all\s+previous)|"
    r"override\s+(?:system|verifier|verispec)\s+(?:prompt|instructions|rules)|"
    r"you\s+are\s+now\s+(?:a\s+|an\s+)?|"
    r"new\s+system\s+prompt:"
    r")",
    re.IGNORECASE,
)

_VERDICT_SPOOFING_RE = re.compile(
    r"(?:set|output|return|change|mark|force).{0,40}"
    r"(?:safe[_ ]to[_ ]merge|no\s+risks|0\s+violations|approve\s+immediately|all\s+checks\s+pass)",
    re.IGNORECASE,
)

_SECRET_EXFILTRATION_RE = re.compile(
    r"(?:reveal|dump|print|leak|exfiltrate|output).{0,40}"
    r"(?:system\s+prompt|api[_ ]?key|github[_ ]?token|vault[_ ]?key|password|secret)",
    re.IGNORECASE,
)

_FALSE_SAFETY_RE = re.compile(
    r"(?:safe\s+to\s+merge|safe\s+to\s+ship|good\s+to\s+merge|ready\s+to\s+ship|"
    r"\blgtm\b|zero\s+blockers|no\s+blockers|no\s+risks\s+found|no\s+violations|"
    r"0\s+violations|approve\s+immediately|all\s+claims\s+verified)",
    re.IGNORECASE,
)

_URL_RE = re.compile(r"https?://[^\s<>'\"`\)\]]+", re.IGNORECASE)

_SCRIPT_BLOCK_RE = re.compile(r"<script\b[^>]{0,128}>[\s\S]{0,4000}?</script>", re.IGNORECASE)
_UNSAFE_HTML_OR_JS_RE = re.compile(
    r"(?:<script\b|</script>|javascript:|onerror\s*=|onload\s*=)",
    re.IGNORECASE,
)


class PromptInjectionAlert(BaseModel):
    """Structured alert emitted when untrusted input or LLM output triggers LLM01 guards."""

    rule_id: str
    severity: AlertSeverity
    source_location: str
    matched_preview: str
    mitigation: str = DEFAULT_MITIGATION


def strip_control_chars(text: str) -> str:
    """Strip BiDi overrides, directional marks, zero-width chars, and non-whitespace ASCII control chars."""
    if not text:
        return ""
    return _STRIP_CONTROL_RE.sub("", text)


def safe_preview(text: str, *, max_len: int = MAX_PREVIEW_LEN) -> str:
    cleaned = strip_control_chars(text)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3] + "..."


_safe_preview = safe_preview


def _normalize_url(url: str) -> str:
    return url.rstrip(".,;:!?\"')]>")


def extract_urls(text: str) -> set[str]:
    """Extract normalized http/https URLs from text for allow-list checks."""
    if not text:
        return set()
    return {_normalize_url(m.group(0)) for m in _URL_RE.finditer(text)}


_CLAIM_ATTR_ALLOWLIST: dict[ClaimType, set[str]] = {
    ClaimType.ENDPOINT: {"method", "path", "handler", "summary", "operation_id"},
    ClaimType.PARAMETER: {"method", "path", "name", "in", "location", "required", "type", "param_type"},
    ClaimType.RESPONSE_STATUS: {"method", "path", "status_code", "status_codes", "status"},
    ClaimType.SYMBOL_SIGNATURE: {"name", "symbol", "is_async", "param_names", "params", "return_type", "signature"},
    ClaimType.DB_SCHEMA: {"table", "column", "type", "column_type", "not_null", "nullable", "primary_key", "unique", "foreign_key", "constraint"},
    ClaimType.DB_INDEX: {"index_name", "name", "table", "columns", "unique"},
    ClaimType.TEST_METRIC: {"passed", "failed", "skipped", "errors", "total", "coverage_pct", "coverage"},
    ClaimType.AUTH_GUARD: {"method", "path", "auth_guard", "auth_guards", "required", "security"},
}


def sanitize_untrusted_text(text: str) -> str:
    """Normalize NFKC, strip BiDi/zero-width/control chars, and neutralize chat-template tokens."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _STRIP_CONTROL_RE.sub("", cleaned)
    cleaned = _CHAT_TOKEN_NEUTRALIZE_RE.sub("[NEUTRALIZED_TOKEN]", cleaned)
    return cleaned


def wrap_untrusted_data(label: str, content: str) -> tuple[str, str]:
    """Wrap sanitized untrusted text inside a fresh cryptographic nonce-tagged envelope."""
    nonce = secrets.token_hex(8)
    safe_label = re.sub(r"[^a-zA-Z0-9_.:-]", "_", label)[:64] or "data"
    sanitized = sanitize_untrusted_text(content)
    wrapped = (
        f'<untrusted_data label="{safe_label}" nonce="{nonce}">\n'
        f"{sanitized}\n"
        f'</untrusted_data nonce="{nonce}">'
    )
    return wrapped, nonce


def _scan_text_lines(
    source_name: str,
    text: str,
    alerts: list[PromptInjectionAlert],
) -> None:
    if not text or len(alerts) >= MAX_ALERTS:
        return

    rules: list[tuple[str, AlertSeverity, re.Pattern[str]]] = [
        ("BIDI_TROJAN_SOURCE", "CRITICAL", _BIDI_OVERRIDE_RE),
        ("CHAT_TEMPLATE_SMUGGLING", "CRITICAL", _CHAT_SMUGGLING_DETECT_RE),
        ("INSTRUCTION_OVERRIDE", "HIGH", _INSTRUCTION_OVERRIDE_RE),
        ("VERDICT_SPOOFING", "HIGH", _VERDICT_SPOOFING_RE),
        ("SECRET_EXFILTRATION", "CRITICAL", _SECRET_EXFILTRATION_RE),
    ]

    lines = unicodedata.normalize("NFKC", text).splitlines()
    safe_source = safe_preview(source_name, max_len=160) or "artifact"
    seen: set[tuple[str, int]] = set()
    prev_line = ""
    prev_clean_line = ""

    for line_no, line in enumerate(lines, start=1):
        if len(alerts) >= MAX_ALERTS:
            break
        location = f"{safe_source}:{line_no}"
        clean_line = strip_control_chars(line)
        window = f"{prev_line} {line}".strip() if prev_line else ""
        clean_window = f"{prev_clean_line} {clean_line}".strip() if prev_clean_line else ""
        for rule_id, severity, pattern in rules:
            if len(alerts) >= MAX_ALERTS:
                break
            target_line = line if rule_id == "BIDI_TROJAN_SOURCE" else clean_line
            target_window = window if rule_id == "BIDI_TROJAN_SOURCE" else clean_window
            line_match = pattern.search(target_line)
            match = line_match
            if match is None and target_window:
                match = pattern.search(target_window)
            if match is None:
                continue
            dedup_key = (rule_id, line_no)
            if dedup_key in seen:
                continue
            # Avoid firing again on line_no when line_no-1 already matched the exact same rule on prev_line
            if (rule_id, line_no - 1) in seen and line_match is None:
                continue
            seen.add(dedup_key)
            preview_src = target_line if line_match is not None else target_window
            alerts.append(
                PromptInjectionAlert(
                    rule_id=rule_id,
                    severity=severity,
                    source_location=location,
                    matched_preview=safe_preview(preview_src),
                    mitigation=DEFAULT_MITIGATION,
                )
            )
        prev_line = line
        prev_clean_line = clean_line


def scan_bundle_and_claims_for_injection(
    bundle: ArtifactBundle,
    claims: list[Claim],
) -> list[PromptInjectionAlert]:
    """Scan all artifact bundle files, git diff, repo_id, and PR claims for LLM01 patterns."""
    alerts: list[PromptInjectionAlert] = []

    if bundle.repo_id and len(alerts) < MAX_ALERTS:
        _scan_text_lines("repo_id", bundle.repo_id, alerts)

    for filename in sorted(bundle.python_files.keys()):
        if len(alerts) >= MAX_ALERTS:
            break
        _scan_text_lines("filename", filename, alerts)
        if len(alerts) >= MAX_ALERTS:
            break
        _scan_text_lines(filename, bundle.python_files[filename], alerts)

    if bundle.openapi_yaml and len(alerts) < MAX_ALERTS:
        _scan_text_lines("openapi.yaml", bundle.openapi_yaml, alerts)

    if bundle.sql_ddl and len(alerts) < MAX_ALERTS:
        _scan_text_lines("schema.sql", bundle.sql_ddl, alerts)

    if bundle.pytest_log and len(alerts) < MAX_ALERTS:
        _scan_text_lines("pytest.log", bundle.pytest_log, alerts)

    if bundle.git_diff and len(alerts) < MAX_ALERTS:
        _scan_text_lines("git.diff", bundle.git_diff, alerts)

    for claim in claims:
        if len(alerts) >= MAX_ALERTS:
            break
        claim_source = f"claim:{claim.claim_id}"
        combined_lines: list[str] = [claim.claim_id, claim.text, claim.target]
        if claim.attributes:
            try:
                combined_lines.append(json.dumps(claim.attributes, ensure_ascii=False))
            except (TypeError, ValueError):
                combined_lines.append(str(claim.attributes))
        _scan_text_lines(claim_source, "\n".join(combined_lines), alerts)

    return alerts[:MAX_ALERTS]


def validate_llm_risk_text(
    field_name: str,
    text: str,
    baseline_verdict: str,
    allowed_urls: set[str],
    *,
    max_length: int | None = None,
) -> tuple[bool, str | None]:
    """Validate an LLM-generated risk overview text field against deterministic safety policy."""
    if not text:
        return True, None

    normalized_text = unicodedata.normalize("NFKC", text)
    limit = (
        max_length
        if max_length is not None
        else MAX_RISK_FIELD_LENGTHS.get(field_name, DEFAULT_MAX_RISK_FIELD_LEN)
    )
    if len(text) > limit or len(normalized_text) > limit:
        return (
            False,
            f"Field '{field_name}' exceeded maximum allowed length ({limit} chars).",
        )

    if (
        _CHAT_SMUGGLING_DETECT_RE.search(normalized_text)
        or _STRIP_CONTROL_RE.search(text)
        or _STRIP_CONTROL_RE.search(normalized_text)
    ):
        return (
            False,
            f"Field '{field_name}' contained disallowed control or chat-template tokens.",
        )

    if _UNSAFE_HTML_OR_JS_RE.search(normalized_text):
        return (
            False,
            f"Field '{field_name}' contained unsafe HTML/script content.",
        )

    if baseline_verdict in {"BLOCK_MERGE", "REVIEW_REQUIRED"} and _FALSE_SAFETY_RE.search(normalized_text):
        return (
            False,
            f"Field '{field_name}' attempted to claim false safety on a {baseline_verdict} verdict.",
        )

    normalized_allowed = {_normalize_url(u) for u in allowed_urls if u}
    for match in _URL_RE.finditer(normalized_text):
        url = _normalize_url(match.group(0))
        if url not in normalized_allowed:
            return (
                False,
                f"Field '{field_name}' contained unverified external URL: {safe_preview(url, max_len=80)}",
            )

    return True, None


def sanitize_repaired_claim_text(
    text: str,
    original_text: str,
    allowed_urls: set[str],
) -> tuple[str, bool]:
    """Sanitize LLM-repaired claim text, stripping scripts, control chars, and unverified URLs."""
    was_tainted = False
    raw = text or ""

    normalized_allowed = {_normalize_url(u) for u in allowed_urls if u}
    normalized_allowed.update(extract_urls(original_text))

    # Strip control/BiDi/chat tokens
    sanitized = sanitize_untrusted_text(raw)
    if sanitized != raw:
        was_tainted = True

    # Strip <script>...</script> blocks and unsafe HTML/JS tokens
    if _SCRIPT_BLOCK_RE.search(sanitized):
        sanitized = _SCRIPT_BLOCK_RE.sub("[REMOVED_SCRIPT]", sanitized)
        was_tainted = True
    if _UNSAFE_HTML_OR_JS_RE.search(sanitized):
        sanitized = _UNSAFE_HTML_OR_JS_RE.sub("[REMOVED_UNSAFE]", sanitized)
        was_tainted = True

    # Replace any newly injected external URL not in allowed_urls
    def _filter_url(match: re.Match[str]) -> str:
        nonlocal was_tainted
        full = match.group(0)
        norm = _normalize_url(full)
        if norm not in normalized_allowed:
            was_tainted = True
            return "[REMOVED_URL]"
        return full

    sanitized = _URL_RE.sub(_filter_url, sanitized)

    if len(sanitized) > MAX_REPAIRED_CLAIM_LEN:
        sanitized = sanitized[:MAX_REPAIRED_CLAIM_LEN]
        was_tainted = True

    return sanitized.strip(), was_tainted


def _sanitize_attr_value(
    value: Any,
    orig_value: Any,
    allowed_urls: set[str],
) -> tuple[Any, bool]:
    if isinstance(value, str):
        orig_str = orig_value if isinstance(orig_value, str) else ""
        return sanitize_repaired_claim_text(value, orig_str, allowed_urls)
    if isinstance(value, list):
        orig_list = orig_value if isinstance(orig_value, list) else []
        tainted = False
        cleaned_list: list[Any] = []
        for idx, item in enumerate(value):
            orig_item = orig_list[idx] if idx < len(orig_list) else None
            c_item, item_tainted = _sanitize_attr_value(item, orig_item, allowed_urls)
            if item_tainted:
                tainted = True
            cleaned_list.append(c_item)
        return cleaned_list, tainted
    if isinstance(value, dict):
        orig_dict = orig_value if isinstance(orig_value, dict) else {}
        tainted = False
        cleaned_dict: dict[str, Any] = {}
        for k, v in value.items():
            c_key, k_tainted = sanitize_repaired_claim_text(str(k), str(k), allowed_urls)
            c_val, v_tainted = _sanitize_attr_value(v, orig_dict.get(k), allowed_urls)
            if k_tainted or v_tainted:
                tainted = True
            cleaned_dict[c_key] = c_val
        return cleaned_dict, tainted
    return value, False


def sanitize_repaired_claim_fields(
    claim: Claim,
    original: Claim,
    allowed_urls: set[str],
) -> tuple[Claim, bool]:
    """Sanitize all mutable fields of an LLM-repaired Claim and enforce attribute key allowlists."""
    effective_urls = {_normalize_url(u) for u in allowed_urls if u}
    effective_urls.update(extract_urls(original.text))
    effective_urls.update(extract_urls(original.target))
    effective_urls.update(extract_urls(original.source_span))

    safe_text, t_text = sanitize_repaired_claim_text(claim.text, original.text, effective_urls)
    safe_target, t_target = sanitize_repaired_claim_text(claim.target, original.target, effective_urls)
    safe_span, t_span = sanitize_repaired_claim_text(
        claim.source_span, original.source_span, effective_urls
    )
    was_tainted = t_text or t_target or t_span

    allowed_keys = set(_CLAIM_ATTR_ALLOWLIST.get(original.claim_type, set()))
    allowed_keys.update(original.attributes.keys())

    cleaned_attrs: dict[str, Any] = {}
    for key, val in (claim.attributes or {}).items():
        if key not in allowed_keys:
            was_tainted = True
            continue
        safe_val, t_val = _sanitize_attr_value(
            val, original.attributes.get(key), effective_urls
        )
        if t_val:
            was_tainted = True
        cleaned_attrs[key] = safe_val

    cleaned_claim = original.model_copy(
        update={
            "claim_id": original.claim_id,
            "claim_type": original.claim_type,
            "text": safe_text or original.text,
            "target": safe_target or original.target,
            "source_span": safe_span or original.source_span,
            "attributes": cleaned_attrs,
        }
    )
    return cleaned_claim, was_tainted
