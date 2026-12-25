"""OpenAPI 3.x YAML extractor for paths, methods, parameters, schemas, and security."""

from __future__ import annotations

import hashlib
from typing import Any

import yaml

from verispec.schemas import GroundTruthFact

_HTTP_METHODS = {"get", "post", "put", "delete", "patch", "options", "head", "trace"}
_MAX_OPENAPI_CHARS = 512 * 1024


class _NoAliasSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects alias nodes to prevent billion-laughs DoS."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            raise yaml.YAMLError("YAML aliases are not allowed.")
        return super().compose_node(parent, index)


def _make_fact_id(kind: str, file_path: str, key: str) -> str:
    digest = hashlib.sha256(f"{kind}:{file_path}:{key}".encode("utf-8")).hexdigest()[:10]
    return f"{kind}:{digest}"


def _resolve_ref(doc: dict[str, Any], schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {}
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/"):
        cur: Any = doc
        for part in ref[2:].split("/"):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return schema
        if isinstance(cur, dict):
            return cur
    return schema


def _extract_schema_fields(doc: dict[str, Any], schema: Any) -> dict[str, str]:
    resolved = _resolve_ref(doc, schema)
    props = resolved.get("properties")
    if not isinstance(props, dict):
        return {}
    fields: dict[str, str] = {}
    for prop_name, prop_def in props.items():
        p = _resolve_ref(doc, prop_def)
        prop_type = p.get("type", "any")
        if prop_type == "array":
            items = _resolve_ref(doc, p.get("items", {}))
            item_type = items.get("type", "any")
            fields[prop_name] = f"array<{item_type}>"
        else:
            fields[prop_name] = str(prop_type)
    return fields


def _find_line(raw_yaml: str, needle: str) -> int:
    for idx, line in enumerate(raw_yaml.splitlines(), start=1):
        if needle in line:
            return idx
    return 1


def extract_openapi_facts(openapi_yaml: str, file_path: str = "openapi.yaml") -> list[GroundTruthFact]:
    """Parse OpenAPI 3.x YAML and return GroundTruthFact records.

    Handles missing, empty, or malformed YAML gracefully without raising.
    """
    if not openapi_yaml or not openapi_yaml.strip():
        return []

    if len(openapi_yaml) > _MAX_OPENAPI_CHARS:
        return [
            GroundTruthFact(
                fact_id=_make_fact_id("openapi_parse_error", file_path, "SizeLimit"),
                kind="openapi_parse_error",
                key=f"{file_path}:SizeLimit",
                file_path=file_path,
                line_start=1,
                line_end=1,
                attributes={"error": "OpenAPI YAML exceeds maximum allowed size (512 KiB)."},
                snippet="OpenAPI YAML exceeds maximum allowed size (512 KiB).",
            )
        ]

    try:
        doc = yaml.load(openapi_yaml, Loader=_NoAliasSafeLoader)
    except yaml.YAMLError as exc:
        return [
            GroundTruthFact(
                fact_id=_make_fact_id("openapi_parse_error", file_path, "YAMLError"),
                kind="openapi_parse_error",
                key=f"{file_path}:YAMLError",
                file_path=file_path,
                line_start=1,
                line_end=1,
                attributes={"error": str(exc)},
                snippet=f"Malformed OpenAPI YAML: {exc}",
            )
        ]

    if not isinstance(doc, dict):
        return []

    facts: list[GroundTruthFact] = []

    components = doc.get("components") if isinstance(doc.get("components"), dict) else {}
    security_schemes = (
        components.get("securitySchemes") if isinstance(components.get("securitySchemes"), dict) else {}
    )
    for scheme_name, scheme_def in security_schemes.items():
        if not isinstance(scheme_def, dict):
            continue
        line_no = _find_line(openapi_yaml, f"{scheme_name}:")
        facts.append(
            GroundTruthFact(
                fact_id=_make_fact_id("openapi_security", file_path, scheme_name),
                kind="openapi_security",
                key=scheme_name,
                file_path=file_path,
                line_start=line_no,
                line_end=line_no,
                attributes={
                    "scheme_name": scheme_name,
                    "type": scheme_def.get("type"),
                    "scheme": scheme_def.get("scheme"),
                    "bearer_format": scheme_def.get("bearerFormat"),
                    "in": scheme_def.get("in"),
                },
                snippet=f"securityScheme {scheme_name}: {scheme_def}",
            )
        )

    global_security = doc.get("security") if isinstance(doc.get("security"), list) else []
    global_schemes = [
        name for item in global_security if isinstance(item, dict) for name in item.keys()
    ]

    paths = doc.get("paths")
    if not isinstance(paths, dict):
        return facts

    for path, path_item in paths.items():
        if not isinstance(path_item, dict):
            continue
        path_params = path_item.get("parameters") if isinstance(path_item.get("parameters"), list) else []
        path_line = _find_line(openapi_yaml, f"{path}:")

        for method_raw, op in path_item.items():
            method = str(method_raw).lower()
            if method not in _HTTP_METHODS or not isinstance(op, dict):
                continue

            method_upper = method.upper()
            endpoint_key = f"{method_upper} {path}"

            # Parameters (path-level + operation-level)
            params: list[dict[str, Any]] = []
            for p_raw in list(path_params) + list(op.get("parameters") or []):
                p = _resolve_ref(doc, p_raw)
                if not isinstance(p, dict) or "name" not in p:
                    continue
                schema = _resolve_ref(doc, p.get("schema", {}))
                params.append(
                    {
                        "name": p["name"],
                        "in": p.get("in", "query"),
                        "required": bool(p.get("required", p.get("in") == "path")),
                        "type": schema.get("type", "any"),
                    }
                )

            # Request body properties
            request_body_fields: dict[str, str] = {}
            req_body = op.get("requestBody")
            if isinstance(req_body, dict):
                content = req_body.get("content")
                if isinstance(content, dict):
                    json_content = content.get("application/json") or next(iter(content.values()), None)
                    if isinstance(json_content, dict):
                        request_body_fields = _extract_schema_fields(doc, json_content.get("schema"))

            # Responses
            responses_raw = op.get("responses") if isinstance(op.get("responses"), dict) else {}
            status_codes: list[str] = []
            response_schemas: dict[str, dict[str, str]] = {}
            for code, resp_def in responses_raw.items():
                code_str = str(code)
                status_codes.append(code_str)
                if isinstance(resp_def, dict):
                    content = resp_def.get("content")
                    if isinstance(content, dict):
                        json_content = content.get("application/json") or next(iter(content.values()), None)
                        if isinstance(json_content, dict):
                            response_schemas[code_str] = _extract_schema_fields(
                                doc, json_content.get("schema")
                            )

            # Security
            op_security = op.get("security")
            if isinstance(op_security, list):
                security_req = [
                    name for item in op_security if isinstance(item, dict) for name in item.keys()
                ]
            else:
                security_req = list(global_schemes)

            param_summary = ", ".join(
                f"{p['name']}:{p['type']}({p['in']}{'*' if p['required'] else ''})" for p in params
            )
            snippet_parts = [f"{endpoint_key}"]
            if param_summary:
                snippet_parts.append(f"params=[{param_summary}]")
            if request_body_fields:
                snippet_parts.append(f"body={request_body_fields}")
            if status_codes:
                snippet_parts.append(f"responses={status_codes}")
            if response_schemas:
                snippet_parts.append(f"resp_schemas={response_schemas}")
            if security_req:
                snippet_parts.append(f"security={security_req}")

            facts.append(
                GroundTruthFact(
                    fact_id=_make_fact_id("openapi_endpoint", file_path, endpoint_key),
                    kind="openapi_endpoint",
                    key=endpoint_key,
                    file_path=file_path,
                    line_start=path_line,
                    line_end=path_line,
                    attributes={
                        "method": method_upper,
                        "path": path,
                        "operation_id": op.get("operationId"),
                        "params": params,
                        "param_names": [p["name"] for p in params],
                        "request_body_fields": request_body_fields,
                        "status_codes": status_codes,
                        "response_schemas": response_schemas,
                        "security": security_req,
                    },
                    snippet=" | ".join(snippet_parts),
                )
            )

    return facts
