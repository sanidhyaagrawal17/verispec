"""Pure deterministic verification rules (zero LLM calls) for all 8 ClaimTypes."""

from __future__ import annotations

import difflib
import re
from typing import Any, Callable

from verispec.ground_truth.slicer import GroundTruthGraph, _normalize_path
from verispec.schemas import Claim, ClaimType, Counterexample, GroundTruthFact

_HTTP_METHODS = {"GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD", "TRACE"}

_API_TYPE_ALIASES = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
    "any": "any",
    "none": "null",
    "null": "null",
}

_SQL_TYPE_ALIASES = {
    "int": "integer",
    "int4": "integer",
    "integer": "integer",
    "int8": "bigint",
    "bigint": "bigint",
    "int2": "smallint",
    "smallint": "smallint",
    "bool": "boolean",
    "boolean": "boolean",
    "serial": "serial",
    "bigserial": "bigserial",
    "float": "real",
    "float4": "real",
    "real": "real",
    "float8": "double precision",
    "double": "double precision",
    "double precision": "double precision",
    "timestamptz": "timestamp with time zone",
}

_INT_RE = re.compile(r"\b([1-5]\d{2})\b")
_WS_RE = re.compile(r"\s+")


def _normalize_api_type(raw: Any) -> str:
    if raw is None:
        return ""
    s = _WS_RE.sub("", str(raw).strip().lower())
    s = s.strip("\"'")
    # Handle Optional[X] or X | None
    if s.startswith("optional[") and s.endswith("]"):
        s = s[9:-1]
    elif "|" in s:
        parts = [p for p in s.split("|") if p not in {"none", "null"}]
        if len(parts) == 1:
            s = parts[0]
    if s in _API_TYPE_ALIASES:
        return _API_TYPE_ALIASES[s]
    if s.startswith("list[") and s.endswith("]"):
        inner = _normalize_api_type(s[5:-1])
        return f"array<{inner}>"
    if s.startswith("array<") and s.endswith(">"):
        inner = _normalize_api_type(s[6:-1])
        return f"array<{inner}>"
    return s


def _normalize_sql_type(raw: Any) -> str:
    if raw is None:
        return ""
    s = _WS_RE.sub(" ", str(raw).strip().lower())
    if s in _SQL_TYPE_ALIASES:
        return _SQL_TYPE_ALIASES[s]
    # Remove spaces before paren, e.g. VARCHAR (255) -> varchar(255)
    s = re.sub(r"\s*\(", "(", s)
    s = re.sub(r"\s*\)", ")", s)
    return s


def _normalize_return_type(raw: Any) -> str:
    if raw is None:
        return ""
    return _WS_RE.sub("", str(raw).strip()).strip("\"'")


def _parse_method_and_path(claim: Claim) -> tuple[str, str]:
    attrs = claim.attributes
    method = str(attrs.get("method", "")).strip().upper()
    path = str(attrs.get("path", "")).strip()
    target = claim.target.strip()
    if (not method or not path) and " " in target:
        parts = target.split(None, 1)
        if parts[0].upper() in _HTTP_METHODS:
            method = method or parts[0].upper()
            path = path or parts[1].strip()
    if not path and target.startswith("/"):
        path = target
    return method, path


def _close_matches(needle: str, candidates: list[str], n: int = 3, cutoff: float = 0.4) -> list[str]:
    unique = list(dict.fromkeys(c for c in candidates if c))
    if not needle or not unique:
        return unique[:n]
    return difflib.get_close_matches(needle, unique, n=n, cutoff=cutoff)


def _format_evidence(facts: list[GroundTruthFact], fallback: str = "no matching ground-truth facts") -> str:
    if not facts:
        return fallback
    parts = [f"{f.key} ({f.file_path}:{f.line_start})" for f in facts[:3]]
    return "; ".join(parts)


def _facts_by_kind(graph: GroundTruthGraph, *kinds: str) -> list[GroundTruthFact]:
    kind_set = set(kinds)
    return [f for f in graph.facts.values() if f.kind in kind_set]


def _find_endpoint_facts(
    graph: GroundTruthGraph, method: str, path: str
) -> tuple[list[GroundTruthFact], list[GroundTruthFact]]:
    """Return (exact_matches, same_path_other_method_matches)."""
    norm_path = _normalize_path(path) if path else ""
    exact: list[GroundTruthFact] = []
    same_path: list[GroundTruthFact] = []
    for fact in _facts_by_kind(graph, "route", "openapi_endpoint"):
        f_method = str(fact.attributes.get("method", "")).upper()
        f_path = _normalize_path(str(fact.attributes.get("path", "")))
        if norm_path and f_path == norm_path:
            if not method or f_method == method:
                exact.append(fact)
            else:
                same_path.append(fact)
    return exact, same_path


def _endpoint_not_found_counterexample(
    claim: Claim, graph: GroundTruthGraph, method: str, path: str
) -> Counterexample:
    all_eps = _facts_by_kind(graph, "route", "openapi_endpoint")
    ep_keys = [f.key for f in all_eps]
    claimed = f"{method} {path}".strip() or claim.target
    close = _close_matches(claimed, ep_keys)
    close_facts = [f for f in all_eps if f.key in close]
    ref_fact = close_facts[0] if close_facts else (all_eps[0] if all_eps else None)
    nearest = (
        _format_evidence(close_facts)
        if close_facts
        else (f"closest: {', '.join(close)}" if close else "no endpoints extracted")
    )
    return Counterexample(
        claim_id=claim.claim_id,
        violation_type="ENDPOINT_NOT_FOUND",
        claimed_value=claimed,
        ground_truth_value=", ".join(close) if close else "absent",
        nearest_valid_evidence=nearest,
        repair_hint=(
            f"Replace endpoint '{claimed}' with one of the verified endpoints: {', '.join(close)}."
            if close
            else f"Remove unverified endpoint claim '{claimed}'; no endpoints exist in ground truth."
        ),
        file_path=ref_fact.file_path if ref_fact else "",
        line_start=ref_fact.line_start if ref_fact else 0,
    )


def verify_endpoint(claim: Claim, graph: GroundTruthGraph) -> list[Counterexample]:
    method, path = _parse_method_and_path(claim)
    exact, same_path = _find_endpoint_facts(graph, method, path)

    if not exact:
        if same_path:
            valid_methods = sorted({str(f.attributes.get("method", "")).upper() for f in same_path})
            ref = same_path[0]
            return [
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="WRONG_HTTP_METHOD",
                    claimed_value=f"{method} {path}".strip(),
                    ground_truth_value=", ".join(f"{m} {ref.attributes.get('path', path)}" for m in valid_methods),
                    nearest_valid_evidence=_format_evidence(same_path),
                    repair_hint=(
                        f"Update HTTP method for '{path}' from {method} to {'/'.join(valid_methods)}."
                    ),
                    file_path=ref.file_path,
                    line_start=ref.line_start,
                )
            ]
        return [_endpoint_not_found_counterexample(claim, graph, method, path)]

    # Optional handler check
    claimed_handler = claim.attributes.get("handler")
    if claimed_handler:
        handlers = [
            str(f.attributes.get("handler", ""))
            for f in exact
            if f.kind == "route" and f.attributes.get("handler")
        ]
        if handlers and str(claimed_handler) not in handlers:
            ref = exact[0]
            return [
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="ENDPOINT_HANDLER_MISMATCH",
                    claimed_value=str(claimed_handler),
                    ground_truth_value=", ".join(sorted(set(handlers))),
                    nearest_valid_evidence=_format_evidence(exact),
                    repair_hint=f"Update handler for '{exact[0].key}' to '{handlers[0]}'.",
                    file_path=ref.file_path,
                    line_start=ref.line_start,
                )
            ]

    return []


def verify_parameter(claim: Claim, graph: GroundTruthGraph) -> list[Counterexample]:
    method, path = _parse_method_and_path(claim)
    exact, same_path = _find_endpoint_facts(graph, method, path)
    if not exact:
        if same_path:
            exact = same_path
        else:
            return [_endpoint_not_found_counterexample(claim, graph, method, path)]

    attrs = claim.attributes
    param_name = str(attrs.get("name") or attrs.get("param") or attrs.get("param_name") or "").strip()
    if not param_name:
        return []

    # Merge parameters across matching route & openapi_endpoint facts
    merged: dict[str, dict[str, Any]] = {}
    param_sources: dict[str, GroundTruthFact] = {}
    for fact in exact:
        for p in fact.attributes.get("params", []):
            pname = str(p.get("name", ""))
            if not pname:
                continue
            entry = merged.setdefault(pname, {})
            for k, v in p.items():
                if v is not None and (k not in entry or entry[k] in (None, "", "any")):
                    entry[k] = v
            param_sources.setdefault(pname, fact)

    if param_name not in merged:
        all_names = list(merged.keys())
        close = _close_matches(param_name, all_names)
        ref = exact[0]
        return [
            Counterexample(
                claim_id=claim.claim_id,
                violation_type="PARAMETER_NOT_FOUND",
                claimed_value=param_name,
                ground_truth_value=", ".join(all_names) if all_names else "none",
                nearest_valid_evidence=(
                    f"closest: {', '.join(close)}; valid params on {ref.key}: {all_names}"
                    if close
                    else f"valid params on {ref.key}: {all_names}"
                ),
                repair_hint=(
                    f"Replace parameter '{param_name}' on {ref.key} with '{close[0]}'."
                    if close
                    else f"Remove unverified parameter '{param_name}' from {ref.key}."
                ),
                file_path=ref.file_path,
                line_start=ref.line_start,
            )
        ]

    actual = merged[param_name]
    ref = param_sources[param_name]
    ces: list[Counterexample] = []

    if "required" in attrs and attrs["required"] is not None:
        claimed_req = bool(attrs["required"])
        actual_req = actual.get("required")
        if actual_req is not None and bool(actual_req) != claimed_req:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="PARAMETER_REQUIRED_MISMATCH",
                    claimed_value=f"{param_name} required={claimed_req}",
                    ground_truth_value=f"{param_name} required={bool(actual_req)}",
                    nearest_valid_evidence=_format_evidence([ref]),
                    repair_hint=(
                        f"Update '{param_name}' required flag on {ref.key} to {bool(actual_req)}."
                    ),
                    file_path=ref.file_path,
                    line_start=ref.line_start,
                )
            )

    claimed_loc = attrs.get("in") or attrs.get("location")
    if claimed_loc is not None:
        actual_loc = actual.get("in")
        if actual_loc is not None and str(claimed_loc).strip().lower() != str(actual_loc).strip().lower():
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="PARAMETER_LOCATION_MISMATCH",
                    claimed_value=f"{param_name} in={claimed_loc}",
                    ground_truth_value=f"{param_name} in={actual_loc}",
                    nearest_valid_evidence=_format_evidence([ref]),
                    repair_hint=f"Update parameter '{param_name}' location on {ref.key} to '{actual_loc}'.",
                    file_path=ref.file_path,
                    line_start=ref.line_start,
                )
            )

    claimed_type = attrs.get("type") or attrs.get("annotation")
    if claimed_type is not None:
        norm_claimed = _normalize_api_type(claimed_type)
        actual_raw = actual.get("type") or actual.get("annotation")
        norm_actual = _normalize_api_type(actual_raw)
        if norm_actual and norm_actual != "any" and norm_claimed != norm_actual:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="PARAMETER_TYPE_MISMATCH",
                    claimed_value=f"{param_name}: {claimed_type}",
                    ground_truth_value=f"{param_name}: {actual_raw}",
                    nearest_valid_evidence=_format_evidence([ref]),
                    repair_hint=f"Update parameter '{param_name}' type on {ref.key} to '{actual_raw}'.",
                    file_path=ref.file_path,
                    line_start=ref.line_start,
                )
            )

    return ces


def _extract_claimed_status_codes(claim: Claim) -> list[int]:
    attrs = claim.attributes
    raw = attrs.get("status_codes")
    if isinstance(raw, (list, tuple, set)):
        return [int(c) for c in raw if str(c).isdigit()]
    single = attrs.get("status_code") if "status_code" in attrs else attrs.get("status")
    if single is not None:
        if isinstance(single, int):
            return [single]
        m = _INT_RE.search(str(single))
        if m:
            return [int(m.group(1))]
    m = _INT_RE.search(claim.text)
    if m:
        return [int(m.group(1))]
    return []


def verify_response_status(claim: Claim, graph: GroundTruthGraph) -> list[Counterexample]:
    method, path = _parse_method_and_path(claim)
    exact, _ = _find_endpoint_facts(graph, method, path)
    if not exact:
        return [_endpoint_not_found_counterexample(claim, graph, method, path)]

    valid_codes: set[int] = set()
    for fact in exact:
        sc = fact.attributes.get("status_code")
        if sc is not None and str(sc).isdigit():
            valid_codes.add(int(sc))
        for code in fact.attributes.get("status_codes", []):
            if str(code).isdigit():
                valid_codes.add(int(code))

    claimed_codes = _extract_claimed_status_codes(claim)
    if not claimed_codes:
        return []

    ref = exact[0]
    if not valid_codes:
        # FastAPI default status code is 200 when unspecified on decorator & no OpenAPI entry exists.
        if all(c == 200 for c in claimed_codes):
            return []
        return [
            Counterexample(
                claim_id=claim.claim_id,
                violation_type="STATUS_CODE_MISMATCH",
                claimed_value=", ".join(str(c) for c in claimed_codes),
                ground_truth_value="unspecified (default 200)",
                nearest_valid_evidence=_format_evidence(exact),
                repair_hint=(
                    f"Endpoint {ref.key} has no explicit status code override; default is 200."
                ),
                file_path=ref.file_path,
                line_start=ref.line_start,
            )
        ]

    invalid = [c for c in claimed_codes if c not in valid_codes]
    if not invalid:
        return []

    sorted_valid = sorted(valid_codes)
    return [
        Counterexample(
            claim_id=claim.claim_id,
            violation_type="STATUS_CODE_MISMATCH",
            claimed_value=", ".join(str(c) for c in invalid),
            ground_truth_value=", ".join(str(c) for c in sorted_valid),
            nearest_valid_evidence=_format_evidence(exact),
            repair_hint=(
                f"Update status code(s) for {ref.key} from {invalid} to verified code(s) {sorted_valid}."
            ),
            file_path=ref.file_path,
            line_start=ref.line_start,
        )
    ]


def verify_symbol_signature(claim: Claim, graph: GroundTruthGraph) -> list[Counterexample]:
    symbols = _facts_by_kind(graph, "python_symbol")
    attrs = claim.attributes
    target = str(attrs.get("qualname") or claim.target or attrs.get("name") or "").strip()
    target_lower = target.lower()

    matched: GroundTruthFact | None = None
    # Priority 1: exact qualname match
    for sym in symbols:
        if sym.key.lower() == target_lower:
            matched = sym
            break
    # Priority 2: short function name match ONLY when target is unqualified (no owner class prefix)
    if matched is None and "." not in target_lower:
        for sym in symbols:
            fname = str(sym.attributes.get("name", "")).lower()
            if target_lower == fname:
                matched = sym
                break

    if matched is None:
        sym_keys = [s.key for s in symbols]
        close = _close_matches(target, sym_keys)
        close_facts = [s for s in symbols if s.key in close]
        ref = close_facts[0] if close_facts else (symbols[0] if symbols else None)
        return [
            Counterexample(
                claim_id=claim.claim_id,
                violation_type="SYMBOL_NOT_FOUND",
                claimed_value=target,
                ground_truth_value=", ".join(close) if close else "absent",
                nearest_valid_evidence=_format_evidence(close_facts),
                repair_hint=(
                    f"Replace symbol '{target}' with verified symbol '{close[0]}'."
                    if close
                    else f"Remove unverified symbol claim '{target}'."
                ),
                file_path=ref.file_path if ref else "",
                line_start=ref.line_start if ref else 0,
            )
        ]

    ces: list[Counterexample] = []
    sattrs = matched.attributes

    if "is_async" in attrs and attrs["is_async"] is not None:
        claimed_async = bool(attrs["is_async"])
        actual_async = bool(sattrs.get("is_async", False))
        if claimed_async != actual_async:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="SYMBOL_ASYNC_MISMATCH",
                    claimed_value=f"is_async={claimed_async}",
                    ground_truth_value=f"is_async={actual_async}",
                    nearest_valid_evidence=f"{sattrs.get('signature', matched.key)} ({matched.file_path}:{matched.line_start})",
                    repair_hint=(
                        f"Update '{matched.key}' to {'async def' if actual_async else 'def'} "
                        f"(is_async={actual_async})."
                    ),
                    file_path=matched.file_path,
                    line_start=matched.line_start,
                )
            )

    claimed_params = attrs.get("param_names")
    if claimed_params is None and isinstance(attrs.get("params"), list):
        claimed_params = [
            p["name"] if isinstance(p, dict) else str(p) for p in attrs["params"]
        ]
    if claimed_params is not None:
        actual_params = [str(p) for p in sattrs.get("param_names", [])]
        claimed_list = [str(p) for p in claimed_params]
        # Allow omitting implicit self/cls on methods
        actual_no_self = [p for p in actual_params if p not in {"self", "cls"}]
        if claimed_list != actual_params and claimed_list != actual_no_self:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="SYMBOL_PARAMS_MISMATCH",
                    claimed_value=f"({', '.join(claimed_list)})",
                    ground_truth_value=f"({', '.join(actual_params)})",
                    nearest_valid_evidence=f"{sattrs.get('signature', matched.key)} ({matched.file_path}:{matched.line_start})",
                    repair_hint=(
                        f"Update parameter list of '{matched.key}' to ({', '.join(actual_params)})."
                    ),
                    file_path=matched.file_path,
                    line_start=matched.line_start,
                )
            )

    if "return_type" in attrs or "return_annotation" in attrs:
        claimed_ret_raw = attrs.get("return_type", attrs.get("return_annotation"))
        actual_ret_raw = sattrs.get("return_type")
        if _normalize_return_type(claimed_ret_raw) != _normalize_return_type(actual_ret_raw):
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="SYMBOL_RETURN_TYPE_MISMATCH",
                    claimed_value=str(claimed_ret_raw),
                    ground_truth_value=str(actual_ret_raw),
                    nearest_valid_evidence=f"{sattrs.get('signature', matched.key)} ({matched.file_path}:{matched.line_start})",
                    repair_hint=(
                        f"Update return annotation of '{matched.key}' to '{actual_ret_raw}'."
                    ),
                    file_path=matched.file_path,
                    line_start=matched.line_start,
                )
            )

    return ces


def verify_db_schema(claim: Claim, graph: GroundTruthGraph) -> list[Counterexample]:
    tables = _facts_by_kind(graph, "sql_table")
    attrs = claim.attributes
    table = str(attrs.get("table", "")).strip().lower()
    column = str(attrs.get("column", "")).strip().lower()
    target = claim.target.strip()
    if not table and "." in target:
        t_part, c_part = target.split(".", 1)
        table = t_part.strip().lower()
        column = column or c_part.strip().lower()
    elif not table:
        table = target.lower()

    table_map = {str(t.attributes.get("table", t.key)).lower(): t for t in tables}
    tbl_fact = table_map.get(table)
    if tbl_fact is None:
        all_tables = list(table_map.keys())
        close = _close_matches(table, all_tables)
        ref = table_map[close[0]] if close else (tables[0] if tables else None)
        return [
            Counterexample(
                claim_id=claim.claim_id,
                violation_type="TABLE_NOT_FOUND",
                claimed_value=table,
                ground_truth_value=", ".join(close) if close else "absent",
                nearest_valid_evidence=(
                    f"{ref.key} ({ref.file_path}:{ref.line_start})" if ref else "no SQL tables extracted"
                ),
                repair_hint=(
                    f"Replace table '{table}' with verified table '{close[0]}'."
                    if close
                    else f"Remove unverified table claim '{table}'."
                ),
                file_path=ref.file_path if ref else "",
                line_start=ref.line_start if ref else 0,
            )
        ]

    tattrs = tbl_fact.attributes
    columns: dict[str, dict[str, Any]] = {
        k.lower(): v for k, v in (tattrs.get("columns") or {}).items()
    }
    primary_keys = {p.lower() for p in tattrs.get("primary_keys", [])}
    foreign_keys = tattrs.get("foreign_keys", [])
    unique_cols = {
        uc[0].lower() for uc in tattrs.get("unique_constraints", []) if len(uc) == 1
    }

    if not column:
        return []

    if column not in columns:
        col_names = list(columns.keys())
        close = _close_matches(column, col_names)
        return [
            Counterexample(
                claim_id=claim.claim_id,
                violation_type="COLUMN_NOT_FOUND",
                claimed_value=f"{table}.{column}",
                ground_truth_value=", ".join(col_names) if col_names else "none",
                nearest_valid_evidence=(
                    f"table {table} ({tbl_fact.file_path}:{tbl_fact.line_start}); closest: {', '.join(close)}"
                    if close
                    else f"table {table} ({tbl_fact.file_path}:{tbl_fact.line_start}); cols={col_names}"
                ),
                repair_hint=(
                    f"Replace column '{table}.{column}' with '{table}.{close[0]}'."
                    if close
                    else f"Remove unverified column '{table}.{column}'."
                ),
                file_path=tbl_fact.file_path,
                line_start=tbl_fact.line_start,
            )
        ]

    cmeta = columns[column]
    ces: list[Counterexample] = []

    claimed_type = attrs.get("type") or attrs.get("column_type")
    if claimed_type is not None:
        actual_type = cmeta.get("type", "")
        if _normalize_sql_type(claimed_type) != _normalize_sql_type(actual_type):
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="COLUMN_TYPE_MISMATCH",
                    claimed_value=f"{table}.{column} {claimed_type}",
                    ground_truth_value=f"{table}.{column} {actual_type}",
                    nearest_valid_evidence=tbl_fact.snippet,
                    repair_hint=f"Update column '{table}.{column}' type to '{actual_type}'.",
                    file_path=tbl_fact.file_path,
                    line_start=tbl_fact.line_start,
                )
            )

    if "not_null" in attrs and attrs["not_null"] is not None:
        claimed_nn = bool(attrs["not_null"])
        actual_nn = bool(cmeta.get("not_null", False))
        if claimed_nn != actual_nn:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="CONSTRAINT_MISMATCH",
                    claimed_value=f"{table}.{column} not_null={claimed_nn}",
                    ground_truth_value=f"{table}.{column} not_null={actual_nn}",
                    nearest_valid_evidence=tbl_fact.snippet,
                    repair_hint=f"Update NOT NULL on '{table}.{column}' to {actual_nn}.",
                    file_path=tbl_fact.file_path,
                    line_start=tbl_fact.line_start,
                )
            )

    if "primary_key" in attrs and attrs["primary_key"] is not None:
        claimed_pk = bool(attrs["primary_key"])
        actual_pk = bool(cmeta.get("primary_key", False)) or (column in primary_keys)
        if claimed_pk != actual_pk:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="CONSTRAINT_MISMATCH",
                    claimed_value=f"{table}.{column} primary_key={claimed_pk}",
                    ground_truth_value=f"{table}.{column} primary_key={actual_pk}",
                    nearest_valid_evidence=tbl_fact.snippet,
                    repair_hint=f"Update PRIMARY KEY on '{table}.{column}' to {actual_pk}.",
                    file_path=tbl_fact.file_path,
                    line_start=tbl_fact.line_start,
                )
            )

    if "unique" in attrs and attrs["unique"] is not None:
        claimed_uq = bool(attrs["unique"])
        actual_uq = bool(cmeta.get("unique", False)) or (column in unique_cols)
        if claimed_uq != actual_uq:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="CONSTRAINT_MISMATCH",
                    claimed_value=f"{table}.{column} unique={claimed_uq}",
                    ground_truth_value=f"{table}.{column} unique={actual_uq}",
                    nearest_valid_evidence=tbl_fact.snippet,
                    repair_hint=f"Update UNIQUE on '{table}.{column}' to {actual_uq}.",
                    file_path=tbl_fact.file_path,
                    line_start=tbl_fact.line_start,
                )
            )

    if "foreign_key" in attrs or "references" in attrs:
        claimed_fk = attrs.get("foreign_key", attrs.get("references"))
        col_fks = [fk for fk in foreign_keys if str(fk.get("column", "")).lower() == column]
        if isinstance(claimed_fk, bool):
            actual_has_fk = len(col_fks) > 0
            if claimed_fk != actual_has_fk:
                ces.append(
                    Counterexample(
                        claim_id=claim.claim_id,
                        violation_type="FOREIGN_KEY_MISMATCH",
                        claimed_value=f"{table}.{column} foreign_key={claimed_fk}",
                        ground_truth_value=f"{table}.{column} foreign_key={actual_has_fk}",
                        nearest_valid_evidence=tbl_fact.snippet,
                        repair_hint=f"Update FOREIGN KEY flag on '{table}.{column}' to {actual_has_fk}.",
                        file_path=tbl_fact.file_path,
                        line_start=tbl_fact.line_start,
                    )
                )
        elif claimed_fk is not None:
            fk_str = str(claimed_fk).strip().lower()
            valid_targets = [
                f"{str(fk.get('references_table', '')).lower()}.{str(fk.get('references_column', '')).lower()}"
                for fk in col_fks
            ]
            if fk_str not in valid_targets:
                ces.append(
                    Counterexample(
                        claim_id=claim.claim_id,
                        violation_type="FOREIGN_KEY_MISMATCH",
                        claimed_value=f"{table}.{column} -> {claimed_fk}",
                        ground_truth_value=", ".join(valid_targets) if valid_targets else "none",
                        nearest_valid_evidence=tbl_fact.snippet,
                        repair_hint=(
                            f"Update FK target of '{table}.{column}' to '{valid_targets[0]}'."
                            if valid_targets
                            else f"Remove unverified FK claim on '{table}.{column}'."
                        ),
                        file_path=tbl_fact.file_path,
                        line_start=tbl_fact.line_start,
                    )
                )

    return ces


def verify_db_index(claim: Claim, graph: GroundTruthGraph) -> list[Counterexample]:
    indexes = _facts_by_kind(graph, "sql_index")
    attrs = claim.attributes
    index_name = str(attrs.get("index_name") or claim.target or "").strip().lower()

    idx_map = {str(i.attributes.get("index_name", i.key)).lower(): i for i in indexes}
    idx_fact = idx_map.get(index_name)
    if idx_fact is None:
        all_names = list(idx_map.keys())
        close = _close_matches(index_name, all_names)
        ref = idx_map[close[0]] if close else (indexes[0] if indexes else None)
        return [
            Counterexample(
                claim_id=claim.claim_id,
                violation_type="INDEX_NOT_FOUND",
                claimed_value=index_name,
                ground_truth_value=", ".join(close) if close else "absent",
                nearest_valid_evidence=ref.snippet if ref else "no SQL indexes extracted",
                repair_hint=(
                    f"Replace index '{index_name}' with verified index '{close[0]}'."
                    if close
                    else f"Remove unverified index claim '{index_name}'."
                ),
                file_path=ref.file_path if ref else "",
                line_start=ref.line_start if ref else 0,
            )
        ]

    iattrs = idx_fact.attributes
    ces: list[Counterexample] = []

    if "table" in attrs and attrs["table"] is not None:
        claimed_tbl = str(attrs["table"]).strip().lower()
        actual_tbl = str(iattrs.get("table", "")).lower()
        if claimed_tbl != actual_tbl:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="INDEX_TABLE_MISMATCH",
                    claimed_value=claimed_tbl,
                    ground_truth_value=actual_tbl,
                    nearest_valid_evidence=idx_fact.snippet,
                    repair_hint=f"Update table for index '{index_name}' to '{actual_tbl}'.",
                    file_path=idx_fact.file_path,
                    line_start=idx_fact.line_start,
                )
            )

    if "unique" in attrs and attrs["unique"] is not None:
        claimed_uq = bool(attrs["unique"])
        actual_uq = bool(iattrs.get("unique", False))
        if claimed_uq != actual_uq:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="INDEX_UNIQUE_MISMATCH",
                    claimed_value=f"unique={claimed_uq}",
                    ground_truth_value=f"unique={actual_uq}",
                    nearest_valid_evidence=idx_fact.snippet,
                    repair_hint=f"Update unique flag for index '{index_name}' to {actual_uq}.",
                    file_path=idx_fact.file_path,
                    line_start=idx_fact.line_start,
                )
            )

    if "columns" in attrs and attrs["columns"] is not None:
        claimed_cols = [str(c).strip().lower() for c in attrs["columns"]]
        actual_cols = [str(c).strip().lower() for c in iattrs.get("columns", [])]
        if claimed_cols != actual_cols:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="INDEX_COLUMNS_MISMATCH",
                    claimed_value=f"({', '.join(claimed_cols)})",
                    ground_truth_value=f"({', '.join(actual_cols)})",
                    nearest_valid_evidence=idx_fact.snippet,
                    repair_hint=(
                        f"Update indexed column order of '{index_name}' to ({', '.join(actual_cols)})."
                    ),
                    file_path=idx_fact.file_path,
                    line_start=idx_fact.line_start,
                )
            )

    return ces


def verify_test_metric(claim: Claim, graph: GroundTruthGraph) -> list[Counterexample]:
    summaries = _facts_by_kind(graph, "pytest_summary")
    if not summaries:
        return [
            Counterexample(
                claim_id=claim.claim_id,
                violation_type="TEST_SUMMARY_NOT_FOUND",
                claimed_value=claim.text,
                ground_truth_value="no pytest summary extracted",
                nearest_valid_evidence="none",
                repair_hint="Provide a valid pytest log before asserting test metrics.",
                file_path="",
                line_start=0,
            )
        ]

    summary = summaries[0]
    sattrs = summary.attributes
    attrs = claim.attributes
    ces: list[Counterexample] = []

    for metric in ("passed", "failed", "skipped", "errors", "total"):
        if metric in attrs and attrs[metric] is not None:
            claimed_val = int(attrs[metric])
            actual_val = int(sattrs.get(metric, 0))
            if claimed_val != actual_val:
                ces.append(
                    Counterexample(
                        claim_id=claim.claim_id,
                        violation_type="TEST_COUNT_MISMATCH",
                        claimed_value=f"{metric}={claimed_val}",
                        ground_truth_value=f"{metric}={actual_val}",
                        nearest_valid_evidence=summary.snippet,
                        repair_hint=f"Update '{metric}' count from {claimed_val} to {actual_val}.",
                        file_path=summary.file_path,
                        line_start=summary.line_start,
                    )
                )

    if "coverage_pct" in attrs and attrs["coverage_pct"] is not None:
        claimed_cov = float(attrs["coverage_pct"])
        actual_cov = sattrs.get("coverage_pct")
        if actual_cov is None:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="COVERAGE_NOT_FOUND",
                    claimed_value=f"coverage_pct={claimed_cov:.1f}%",
                    ground_truth_value="absent",
                    nearest_valid_evidence=summary.snippet,
                    repair_hint="Remove coverage claim; pytest log contains no coverage report.",
                    file_path=summary.file_path,
                    line_start=summary.line_start,
                )
            )
        elif abs(claimed_cov - float(actual_cov)) > 0.1:
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="COVERAGE_MISMATCH",
                    claimed_value=f"coverage_pct={claimed_cov:.1f}%",
                    ground_truth_value=f"coverage_pct={float(actual_cov):.1f}%",
                    nearest_valid_evidence=summary.snippet,
                    repair_hint=(
                        f"Update coverage_pct from {claimed_cov:.1f}% to {float(actual_cov):.1f}%."
                    ),
                    file_path=summary.file_path,
                    line_start=summary.line_start,
                )
            )

    return ces


def _normalize_guard_name(name: str) -> str:
    return _WS_RE.sub("", name.strip()).lower()


def verify_auth_guard(claim: Claim, graph: GroundTruthGraph) -> list[Counterexample]:
    method, path = _parse_method_and_path(claim)
    exact, _ = _find_endpoint_facts(graph, method, path)
    if not exact:
        return [_endpoint_not_found_counterexample(claim, graph, method, path)]

    valid_guards: list[str] = []
    guard_facts: list[GroundTruthFact] = list(exact)
    norm_path = _normalize_path(path)
    for fact in _facts_by_kind(graph, "auth_guard"):
        f_method = str(fact.attributes.get("method", "")).upper()
        f_path = _normalize_path(str(fact.attributes.get("path", "")))
        if f_path == norm_path and (not method or f_method == method):
            guard_facts.append(fact)
            for g in fact.attributes.get("auth_guards", []):
                valid_guards.append(str(g))

    for fact in exact:
        for g in fact.attributes.get("auth_guards", []):
            valid_guards.append(str(g))
        for s in fact.attributes.get("security", []):
            valid_guards.append(str(s))

    valid_guards = list(dict.fromkeys(valid_guards))
    valid_norm = {_normalize_guard_name(g) for g in valid_guards}
    ref = guard_facts[0]

    attrs = claim.attributes
    claimed_raw = (
        attrs.get("auth_guard")
        or attrs.get("auth_scheme")
        or attrs.get("dependency")
        or attrs.get("security")
    )
    if isinstance(claimed_raw, list):
        claimed_list = [str(g) for g in claimed_raw if str(g).strip()]
    elif claimed_raw is not None:
        claimed_list = [str(claimed_raw)]
    elif isinstance(attrs.get("auth_guards"), list):
        claimed_list = [str(g) for g in attrs["auth_guards"] if str(g).strip()]
    else:
        claimed_list = []

    # Check if claim asserts endpoint is unauthenticated / unprotected
    if attrs.get("required") is False or (
        len(claimed_list) == 1 and claimed_list[0].strip().lower() in {"none", "public", "unauthenticated"}
    ):
        if valid_guards:
            return [
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="AUTH_GUARD_MISMATCH",
                    claimed_value="none (public)",
                    ground_truth_value=", ".join(valid_guards),
                    nearest_valid_evidence=_format_evidence(guard_facts),
                    repair_hint=(
                        f"Endpoint {ref.key} requires authentication: {', '.join(valid_guards)}."
                    ),
                    file_path=ref.file_path,
                    line_start=ref.line_start,
                )
            ]
        return []

    if not claimed_list:
        return []

    all_known_guards = list(valid_guards) + [
        f.key for f in _facts_by_kind(graph, "openapi_security")
    ]
    ces: list[Counterexample] = []
    for cg in claimed_list:
        if _normalize_guard_name(cg) not in valid_norm:
            close = _close_matches(cg, valid_guards or all_known_guards)
            ces.append(
                Counterexample(
                    claim_id=claim.claim_id,
                    violation_type="AUTH_GUARD_MISSING" if not valid_guards else "AUTH_GUARD_MISMATCH",
                    claimed_value=cg,
                    ground_truth_value=", ".join(valid_guards) if valid_guards else "none",
                    nearest_valid_evidence=(
                        f"{_format_evidence(guard_facts)}; guards={valid_guards}"
                        if valid_guards
                        else _format_evidence(guard_facts)
                    ),
                    repair_hint=(
                        f"Replace auth guard '{cg}' on {ref.key} with '{valid_guards[0]}'."
                        if valid_guards
                        else f"Remove auth guard '{cg}' from {ref.key}; no auth dependency found."
                    ),
                    file_path=ref.file_path,
                    line_start=ref.line_start,
                )
            )

    return ces


RuleFn = Callable[[Claim, GroundTruthGraph], list[Counterexample]]

RULE_DISPATCH: dict[ClaimType, RuleFn] = {
    ClaimType.ENDPOINT: verify_endpoint,
    ClaimType.PARAMETER: verify_parameter,
    ClaimType.RESPONSE_STATUS: verify_response_status,
    ClaimType.SYMBOL_SIGNATURE: verify_symbol_signature,
    ClaimType.DB_SCHEMA: verify_db_schema,
    ClaimType.DB_INDEX: verify_db_index,
    ClaimType.TEST_METRIC: verify_test_metric,
    ClaimType.AUTH_GUARD: verify_auth_guard,
}


def verify_claim(claim: Claim, graph: GroundTruthGraph) -> list[Counterexample]:
    """Dispatch a single Claim to its deterministic verification rule."""
    rule = RULE_DISPATCH.get(claim.claim_type)
    if rule is None:
        return [
            Counterexample(
                claim_id=claim.claim_id,
                violation_type="UNSUPPORTED_CLAIM_TYPE",
                claimed_value=str(claim.claim_type),
                ground_truth_value=", ".join(ct.value for ct in ClaimType),
                nearest_valid_evidence="none",
                repair_hint="Use one of the supported ClaimType values.",
            )
        ]
    return rule(claim, graph)
