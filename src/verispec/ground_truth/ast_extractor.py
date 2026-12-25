"""Python AST extractor for functions, methods, FastAPI/Flask routes, and auth guards."""

from __future__ import annotations

import ast
import hashlib
from typing import Any

from verispec.schemas import GroundTruthFact

_HTTP_METHODS = {"get", "post", "put", "delete", "patch", "options", "head", "trace"}
_STATUS_NAME_MAP = {
    "HTTP_200_OK": 200,
    "HTTP_201_CREATED": 201,
    "HTTP_202_ACCEPTED": 202,
    "HTTP_204_NO_CONTENT": 204,
    "HTTP_400_BAD_REQUEST": 400,
    "HTTP_401_UNAUTHORIZED": 401,
    "HTTP_403_FORBIDDEN": 403,
    "HTTP_404_NOT_FOUND": 404,
    "HTTP_409_CONFLICT": 409,
    "HTTP_422_UNPROCESSABLE_ENTITY": 422,
    "HTTP_429_TOO_MANY_REQUESTS": 429,
    "HTTP_500_INTERNAL_SERVER_ERROR": 500,
    "HTTP_503_SERVICE_UNAVAILABLE": 503,
}


def _make_fact_id(kind: str, file_path: str, key: str, line_start: int) -> str:
    digest = hashlib.sha256(f"{kind}:{file_path}:{key}:{line_start}".encode("utf-8")).hexdigest()[:10]
    return f"{kind}:{digest}"


def _safe_unparse(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _join_paths(*parts: str) -> str:
    cleaned = [p.strip("/") for p in parts if p and p.strip("/")]
    if not cleaned:
        return "/"
    return "/" + "/".join(cleaned)


def _extract_const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _extract_status_code(node: ast.AST | None) -> int | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Attribute) and node.attr in _STATUS_NAME_MAP:
        return _STATUS_NAME_MAP[node.attr]
    if isinstance(node, ast.Name) and node.id in _STATUS_NAME_MAP:
        return _STATUS_NAME_MAP[node.id]
    return None


def _extract_depends_calls(node: ast.AST) -> list[str]:
    guards: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = _safe_unparse(sub.func) or ""
            if fn == "Depends" or fn.endswith(".Depends"):
                if sub.args:
                    dep_name = _safe_unparse(sub.args[0])
                    if dep_name:
                        guards.append(dep_name)
            elif fn == "Security" or fn.endswith(".Security"):
                if sub.args:
                    dep_name = _safe_unparse(sub.args[0])
                    if dep_name:
                        guards.append(f"Security({dep_name})")
    return guards


def _collect_router_prefixes(tree: ast.Module) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Collect APIRouter/Blueprint prefixes and include_router/register_blueprint chains."""
    router_prefixes: dict[str, str] = {}
    include_edges: dict[str, list[str]] = {}

    for node in ast.walk(tree):
        # router = APIRouter(prefix="/orders") or bp = Blueprint("orders", __name__, url_prefix="/orders")
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            callee = _safe_unparse(node.value.func) or ""
            if callee.endswith("APIRouter") or callee.endswith("Blueprint"):
                prefix = ""
                for kw in node.value.keywords:
                    if kw.arg in {"prefix", "url_prefix"}:
                        val = _extract_const_str(kw.value)
                        if val is not None:
                            prefix = val
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        router_prefixes[target.id] = prefix
        elif isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Call) and isinstance(node.target, ast.Name):
            callee = _safe_unparse(node.value.func) or ""
            if callee.endswith("APIRouter") or callee.endswith("Blueprint"):
                prefix = ""
                for kw in node.value.keywords:
                    if kw.arg in {"prefix", "url_prefix"}:
                        val = _extract_const_str(kw.value)
                        if val is not None:
                            prefix = val
                router_prefixes[node.target.id] = prefix

        # app.include_router(orders_router, prefix="/api/v1")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"include_router", "register_blueprint"} and node.args:
                parent_name = _safe_unparse(node.func.value) or ""
                child_name = _safe_unparse(node.args[0]) or ""
                mount_prefix = ""
                for kw in node.keywords:
                    if kw.arg in {"prefix", "url_prefix"}:
                        val = _extract_const_str(kw.value)
                        if val is not None:
                            mount_prefix = val
                if child_name:
                    include_edges.setdefault(child_name, []).append(
                        f"{parent_name}|{mount_prefix}"
                    )

    return router_prefixes, include_edges


def _resolve_prefix(
    router_var: str,
    router_prefixes: dict[str, str],
    include_edges: dict[str, list[str]],
    _visited: set[str] | None = None,
) -> str:
    visited = _visited if _visited is not None else set()
    if router_var in visited:
        return router_prefixes.get(router_var, "")
    visited.add(router_var)

    own_prefix = router_prefixes.get(router_var, "")
    parents = include_edges.get(router_var, [])
    if not parents:
        return own_prefix

    parent_name, mount_prefix = parents[0].split("|", 1)
    parent_full = _resolve_prefix(parent_name, router_prefixes, include_edges, visited)
    return _join_paths(parent_full, mount_prefix, own_prefix)


def _extract_params(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[list[dict[str, Any]], list[str]]:
    args = func_node.args
    positional = list(args.posonlyargs) + list(args.args)
    defaults: list[ast.AST | None] = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)

    params: list[dict[str, Any]] = []
    auth_guards: list[str] = []

    for arg, default in zip(positional, defaults):
        default_str = _safe_unparse(default)
        if default is not None:
            auth_guards.extend(_extract_depends_calls(default))
        params.append(
            {
                "name": arg.arg,
                "annotation": _safe_unparse(arg.annotation),
                "default": default_str,
                "required": default is None and arg.arg not in {"self", "cls"},
            }
        )

    if args.vararg:
        params.append(
            {
                "name": f"*{args.vararg.arg}",
                "annotation": _safe_unparse(args.vararg.annotation),
                "default": None,
                "required": False,
            }
        )

    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        default_str = _safe_unparse(default)
        if default is not None:
            auth_guards.extend(_extract_depends_calls(default))
        params.append(
            {
                "name": arg.arg,
                "annotation": _safe_unparse(arg.annotation),
                "default": default_str,
                "required": default is None,
            }
        )

    if args.kwarg:
        params.append(
            {
                "name": f"**{args.kwarg.arg}",
                "annotation": _safe_unparse(args.kwarg.annotation),
                "default": None,
                "required": False,
            }
        )

    return params, auth_guards


def _parse_route_decorator(
    dec: ast.AST,
    router_prefixes: dict[str, str],
    include_edges: dict[str, list[str]],
) -> list[dict[str, Any]]:
    if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
        return []

    attr = dec.func.attr.lower()
    owner = _safe_unparse(dec.func.value) or ""
    route_path: str | None = _extract_const_str(dec.args[0]) if dec.args else None
    methods: list[str] = []
    status_code: int | None = None
    dep_guards: list[str] = []

    if attr in _HTTP_METHODS:
        methods = [attr.upper()]
    elif attr == "route":
        methods = ["GET"]
        for kw in dec.keywords:
            if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                extracted = [_extract_const_str(elt) for elt in kw.value.elts]
                methods = [m.upper() for m in extracted if m]
    elif attr == "api_route":
        methods = ["GET"]
        for kw in dec.keywords:
            if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                extracted = [_extract_const_str(elt) for elt in kw.value.elts]
                methods = [m.upper() for m in extracted if m]
    else:
        return []

    for kw in dec.keywords:
        if kw.arg == "status_code":
            status_code = _extract_status_code(kw.value)
        elif kw.arg == "dependencies":
            dep_guards.extend(_extract_depends_calls(kw.value))
        elif kw.arg == "path" and route_path is None:
            route_path = _extract_const_str(kw.value)

    if route_path is None:
        return []

    prefix = _resolve_prefix(owner, router_prefixes, include_edges)
    full_path = _join_paths(prefix, route_path)

    return [
        {
            "method": method,
            "path": full_path,
            "raw_path": route_path,
            "owner": owner,
            "status_code": status_code,
            "auth_guards": dep_guards,
        }
        for method in methods
    ]


def _slice_lines(source: str, start: int, end: int, max_lines: int = 16) -> str:
    lines = source.splitlines()
    if not lines:
        return ""
    s = max(0, start - 1)
    e = min(len(lines), end)
    selected = lines[s:e]
    if len(selected) > max_lines:
        selected = selected[:max_lines] + ["..."]
    return "\n".join(selected)


def _format_signature(
    qualname: str,
    params: list[dict[str, Any]],
    return_type: str | None,
    is_async: bool,
) -> str:
    parts: list[str] = []
    for p in params:
        s = p["name"]
        if p["annotation"]:
            s += f": {p['annotation']}"
        if p["default"] is not None:
            s += f" = {p['default']}"
        parts.append(s)
    prefix = "async def " if is_async else "def "
    ret = f" -> {return_type}" if return_type else ""
    return f"{prefix}{qualname}({', '.join(parts)}){ret}"


def _visit_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    file_path: str,
    source: str,
    class_name: str | None,
    router_prefixes: dict[str, str],
    include_edges: dict[str, list[str]],
    facts: list[GroundTruthFact],
) -> None:
    qualname = f"{class_name}.{node.name}" if class_name else node.name
    is_async = isinstance(node, ast.AsyncFunctionDef)
    line_start = node.lineno
    line_end = node.end_lineno or node.lineno
    params, param_auth_guards = _extract_params(node)
    return_type = _safe_unparse(node.returns)
    decorators = [_safe_unparse(d) or "" for d in node.decorator_list]

    snippet = _slice_lines(source, line_start, line_end)
    sig_str = _format_signature(qualname, params, return_type, is_async)

    facts.append(
        GroundTruthFact(
            fact_id=_make_fact_id("python_symbol", file_path, qualname, line_start),
            kind="python_symbol",
            key=qualname,
            file_path=file_path,
            line_start=line_start,
            line_end=line_end,
            attributes={
                "qualname": qualname,
                "name": node.name,
                "class_name": class_name,
                "params": params,
                "param_names": [p["name"] for p in params],
                "return_type": return_type,
                "decorators": decorators,
                "is_async": is_async,
                "signature": sig_str,
                "auth_guards": list(dict.fromkeys(param_auth_guards)),
            },
            snippet=snippet,
        )
    )

    for dec in node.decorator_list:
        route_infos = _parse_route_decorator(dec, router_prefixes, include_edges)
        for info in route_infos:
            all_guards = list(dict.fromkeys(info["auth_guards"] + param_auth_guards))
            route_key = f"{info['method']} {info['path']}"
            dec_line = dec.lineno
            status_codes = [info["status_code"]] if info["status_code"] is not None else []
            facts.append(
                GroundTruthFact(
                    fact_id=_make_fact_id("route", file_path, route_key, dec_line),
                    kind="route",
                    key=route_key,
                    file_path=file_path,
                    line_start=dec_line,
                    line_end=line_end,
                    attributes={
                        "method": info["method"],
                        "path": info["path"],
                        "raw_path": info["raw_path"],
                        "owner": info["owner"],
                        "handler": qualname,
                        "status_code": info["status_code"],
                        "status_codes": status_codes,
                        "params": params,
                        "return_type": return_type,
                        "is_async": is_async,
                        "auth_guards": all_guards,
                    },
                    snippet=snippet,
                )
            )
            if all_guards:
                auth_key = f"AUTH {route_key}"
                facts.append(
                    GroundTruthFact(
                        fact_id=_make_fact_id("auth_guard", file_path, auth_key, dec_line),
                        kind="auth_guard",
                        key=auth_key,
                        file_path=file_path,
                        line_start=dec_line,
                        line_end=line_end,
                        attributes={
                            "method": info["method"],
                            "path": info["path"],
                            "handler": qualname,
                            "auth_guards": all_guards,
                        },
                        snippet=f"{route_key} guarded by {', '.join(all_guards)}",
                    )
                )


def _walk_statements(
    stmts: list[ast.stmt],
    file_path: str,
    source: str,
    class_name: str | None,
    router_prefixes: dict[str, str],
    include_edges: dict[str, list[str]],
    facts: list[GroundTruthFact],
) -> None:
    """Recursively visit functions, classes, and routes including inside factories and control blocks."""
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_function(node, file_path, source, class_name, router_prefixes, include_edges, facts)
            # Recurse into function bodies so factory functions (e.g. create_app())
            # and nested route handlers are discovered with accurate line numbers.
            _walk_statements(node.body, file_path, source, None, router_prefixes, include_edges, facts)
        elif isinstance(node, ast.ClassDef):
            _walk_statements(node.body, file_path, source, node.name, router_prefixes, include_edges, facts)
        elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            _walk_statements(node.body, file_path, source, class_name, router_prefixes, include_edges, facts)
            _walk_statements(node.orelse, file_path, source, class_name, router_prefixes, include_edges, facts)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            _walk_statements(node.body, file_path, source, class_name, router_prefixes, include_edges, facts)
        elif isinstance(node, ast.Try):
            _walk_statements(node.body, file_path, source, class_name, router_prefixes, include_edges, facts)
            for handler in node.handlers:
                _walk_statements(handler.body, file_path, source, class_name, router_prefixes, include_edges, facts)
            _walk_statements(node.orelse, file_path, source, class_name, router_prefixes, include_edges, facts)
            _walk_statements(node.finalbody, file_path, source, class_name, router_prefixes, include_edges, facts)
        elif hasattr(ast, "TryStar") and isinstance(node, ast.TryStar):
            _walk_statements(node.body, file_path, source, class_name, router_prefixes, include_edges, facts)
            for handler in node.handlers:
                _walk_statements(handler.body, file_path, source, class_name, router_prefixes, include_edges, facts)
            _walk_statements(node.orelse, file_path, source, class_name, router_prefixes, include_edges, facts)
            _walk_statements(node.finalbody, file_path, source, class_name, router_prefixes, include_edges, facts)


def extract_python_facts(python_files: dict[str, str]) -> list[GroundTruthFact]:
    """Extract symbols, routes, and auth guards from a mapping of relpath -> Python source."""
    facts: list[GroundTruthFact] = []
    for file_path, source in python_files.items():
        if not source or not source.strip():
            continue
        try:
            tree = ast.parse(source, filename=file_path)
        except SyntaxError as exc:
            facts.append(
                GroundTruthFact(
                    fact_id=_make_fact_id("python_parse_error", file_path, "SyntaxError", exc.lineno or 1),
                    kind="python_parse_error",
                    key=f"{file_path}:SyntaxError",
                    file_path=file_path,
                    line_start=exc.lineno or 1,
                    line_end=exc.lineno or 1,
                    attributes={"error": str(exc)},
                    snippet=f"SyntaxError in {file_path} line {exc.lineno}: {exc.msg}",
                )
            )
            continue

        router_prefixes, include_edges = _collect_router_prefixes(tree)
        _walk_statements(tree.body, file_path, source, None, router_prefixes, include_edges, facts)
    return facts
