"""Python AST extractor for functions, methods, FastAPI/Flask routes, and auth guards."""

from __future__ import annotations

import ast
import hashlib
import posixpath
from dataclasses import dataclass, field
from typing import Any

from verispec.schemas import GroundTruthFact

_RouterKey = tuple[str, str, str]


@dataclass
class _RouterInfo:
    prefix: str = ""
    dependencies: list[str] = field(default_factory=list)


@dataclass
class _IncludeEdge:
    parent_key: _RouterKey
    mount_prefix: str = ""
    mount_dependencies: list[str] = field(default_factory=list)


@dataclass
class _ParsedFile:
    file_path: str
    source: str
    tree: ast.Module
    consts: dict[str, str] = field(default_factory=dict)
    imports: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = field(default_factory=dict)
    routers: dict[tuple[str, str], _RouterInfo] = field(default_factory=dict)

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


def _extract_const_str(node: ast.AST | None, consts: dict[str, str] | None = None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if consts is not None and isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _extract_const_str(node.left, consts)
        right = _extract_const_str(node.right, consts)
        if left is not None and right is not None:
            return left + right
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


def _normalize_relpath(file_path: str) -> str:
    norm = file_path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def _module_aliases_for_path(file_path: str) -> list[str]:
    """Generate dotted module path aliases from a file path."""
    norm = _normalize_relpath(file_path)
    if norm.endswith(".py"):
        norm = norm[:-3]
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return []
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return []
    return [".".join(parts[i:]) for i in range(len(parts))]


def _resolve_module_to_file(
    module_name: str,
    alias_to_files: dict[str, list[str]],
) -> str | None:
    if not module_name:
        return None
    candidates = alias_to_files.get(module_name)
    if not candidates:
        return None
    return candidates[0]


def _relative_base_module(file_path: str, level: int) -> str:
    """Compute dotted base package path for a relative import with ``level`` dots."""
    norm = _normalize_relpath(file_path)
    pkg_dir = posixpath.dirname(norm)
    parts = [p for p in pkg_dir.split("/") if p]
    up = max(0, level - 1)
    if up > 0:
        parts = parts[:-up] if up < len(parts) else []
    return ".".join(parts)


def _collect_string_consts(tree: ast.Module) -> dict[str, str]:
    """Collect simple module-level / local string constant assignments."""
    consts: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            val = _extract_const_str(node.value, consts)
            if val is not None:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        consts[target.id] = val
        elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
            val = _extract_const_str(node.value, consts)
            if val is not None:
                consts[node.target.id] = val
    return consts


def _collect_imports(
    file_path: str,
    tree: ast.Module,
    alias_to_files: dict[str, list[str]],
) -> dict[str, tuple[str, str | None]]:
    """Map local imported names/aliases to ``(target_file, target_symbol_or_None)``."""
    imports: dict[str, tuple[str, str | None]] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                target_file = _resolve_module_to_file(alias.name, alias_to_files)
                if target_file is None:
                    continue
                local_name = alias.asname or alias.name
                imports[local_name] = (target_file, None)
        elif isinstance(node, ast.ImportFrom):
            base = _relative_base_module(file_path, node.level) if node.level > 0 else ""
            if node.module:
                full_mod = f"{base}.{node.module}" if base else node.module
            else:
                full_mod = base

            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                # First check if `from pkg import submod` imports a module file directly
                submod_candidate = f"{full_mod}.{alias.name}" if full_mod else alias.name
                submod_file = _resolve_module_to_file(submod_candidate, alias_to_files)
                if submod_file is not None:
                    imports[local_name] = (submod_file, None)
                    continue
                # Otherwise resolve `full_mod` as a module and `alias.name` as a symbol in it
                target_file = _resolve_module_to_file(full_mod, alias_to_files)
                if target_file is not None:
                    imports[local_name] = (target_file, alias.name)
                elif node.level > 0 and node.module:
                    # Fallback: try bare module suffix if repo root differs from package root
                    fallback_file = _resolve_module_to_file(node.module, alias_to_files)
                    if fallback_file is not None:
                        imports[local_name] = (fallback_file, alias.name)

    return imports


def _extract_router_info_from_call(
    call: ast.Call,
    consts: dict[str, str],
) -> _RouterInfo | None:
    callee = _safe_unparse(call.func) or ""
    if not (callee.endswith("APIRouter") or callee.endswith("Blueprint")):
        return None
    prefix = ""
    deps: list[str] = []
    for kw in call.keywords:
        if kw.arg in {"prefix", "url_prefix"}:
            val = _extract_const_str(kw.value, consts)
            if val is not None:
                prefix = val
        elif kw.arg == "dependencies":
            deps.extend(_extract_depends_calls(kw.value))
    return _RouterInfo(prefix=prefix, dependencies=list(dict.fromkeys(deps)))


def _scope_candidates(scope_path: str) -> list[str]:
    """Return scope lookup chain from innermost scope up to module level ``""``."""
    if not scope_path:
        return [""]
    parts = scope_path.split(".")
    return [".".join(parts[:i]) for i in range(len(parts), 0, -1)] + [""]


def _resolve_symbol_target(
    file_path: str,
    symbol: str,
    parsed_files: dict[str, _ParsedFile],
    scope_path: str = "",
    _visited: set[_RouterKey] | None = None,
) -> _RouterKey:
    """Follow local/scoped router definitions and cross-file re-exports to canonical ``(file, scope, var)``."""
    key = (file_path, scope_path, symbol)
    visited = _visited if _visited is not None else set()
    if key in visited:
        return key
    visited.add(key)

    pf = parsed_files.get(file_path)
    if pf is None:
        return key
    for cand_scope in _scope_candidates(scope_path):
        if (cand_scope, symbol) in pf.routers:
            return (file_path, cand_scope, symbol)
    imp = pf.imports.get(symbol)
    if imp is not None:
        target_file, target_symbol = imp
        if target_symbol is not None:
            return _resolve_symbol_target(target_file, target_symbol, parsed_files, scope_path="", _visited=visited)
    return key


def _resolve_owner_key(
    owner_node: ast.AST | None,
    file_path: str,
    parsed_files: dict[str, _ParsedFile],
    scope_path: str = "",
) -> _RouterKey:
    """Resolve an owner expression (e.g. ``router``, ``billing_router``, ``br.router``) to canonical key."""
    if owner_node is None:
        return (file_path, scope_path, "")
    owner_str = _safe_unparse(owner_node) or ""
    if isinstance(owner_node, ast.Name):
        return _resolve_symbol_target(file_path, owner_node.id, parsed_files, scope_path=scope_path)
    if isinstance(owner_node, ast.Attribute):
        pf = parsed_files.get(file_path)
        if pf is not None:
            base_expr = _safe_unparse(owner_node.value) or ""
            imp = pf.imports.get(base_expr)
            if imp is not None and imp[1] is None:
                return _resolve_symbol_target(imp[0], owner_node.attr, parsed_files, scope_path="")
    return (file_path, scope_path, owner_str)


def _iter_nodes_with_scope(node: ast.AST, scope_path: str = ""):
    """Yield ``(ast_node, enclosing_scope_path)`` pairs tracking enclosing class/function scopes."""
    yield node, scope_path
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        child_scope = f"{scope_path}.{node.name}" if scope_path else node.name
        for child in ast.iter_child_nodes(node):
            yield from _iter_nodes_with_scope(child, child_scope)
    else:
        for child in ast.iter_child_nodes(node):
            yield from _iter_nodes_with_scope(child, scope_path)


def _collect_repo_routers_and_edges(
    parsed_files: dict[str, _ParsedFile],
) -> tuple[dict[_RouterKey, _RouterInfo], dict[_RouterKey, list[_IncludeEdge]]]:
    """Pass 1: Collect all APIRouter/Blueprint declarations and include/register edges across the repo."""
    router_infos: dict[_RouterKey, _RouterInfo] = {}
    include_edges: dict[_RouterKey, list[_IncludeEdge]] = {}

    # Sub-pass 1a: collect all router declarations and function maps first
    for file_path, pf in parsed_files.items():
        for node, scope_path in _iter_nodes_with_scope(pf.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                pf.funcs.setdefault(node.name, node)
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                info = _extract_router_info_from_call(node.value, pf.consts)
                if info is not None:
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            pf.routers[(scope_path, target.id)] = info
                            router_infos[(file_path, scope_path, target.id)] = info
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.value, ast.Call)
                and isinstance(node.target, ast.Name)
            ):
                info = _extract_router_info_from_call(node.value, pf.consts)
                if info is not None:
                    pf.routers[(scope_path, node.target.id)] = info
                    router_infos[(file_path, scope_path, node.target.id)] = info

    # Sub-pass 1b: collect include_router / register_blueprint edges using resolved cross-file keys
    for file_path, pf in parsed_files.items():
        for node, scope_path in _iter_nodes_with_scope(pf.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"include_router", "register_blueprint"} and node.args:
                    parent_key = _resolve_owner_key(node.func.value, file_path, parsed_files, scope_path=scope_path)
                    child_key = _resolve_owner_key(node.args[0], file_path, parsed_files, scope_path=scope_path)
                    mount_prefix = ""
                    mount_deps: list[str] = []
                    for kw in node.keywords:
                        if kw.arg in {"prefix", "url_prefix"}:
                            val = _extract_const_str(kw.value, pf.consts)
                            if val is not None:
                                mount_prefix = val
                        elif kw.arg == "dependencies":
                            mount_deps.extend(_extract_depends_calls(kw.value))
                    if child_key[2]:
                        include_edges.setdefault(child_key, []).append(
                            _IncludeEdge(
                                parent_key=parent_key,
                                mount_prefix=mount_prefix,
                                mount_dependencies=list(dict.fromkeys(mount_deps)),
                            )
                        )

    return router_infos, include_edges


def _resolve_mounts(
    router_key: _RouterKey,
    router_infos: dict[_RouterKey, _RouterInfo],
    include_edges: dict[_RouterKey, list[_IncludeEdge]],
    _visited: frozenset[_RouterKey] = frozenset(),
) -> list[tuple[str, list[str]]]:
    """Resolve all ``(prefix, auth_guards)`` mount paths for a router key, safely handling cycles."""
    info = router_infos.get(router_key)
    own_prefix = info.prefix if info is not None else ""
    own_guards = list(info.dependencies) if info is not None else []

    if router_key in _visited:
        return [("", own_guards)]

    edges = include_edges.get(router_key, [])
    if not edges:
        return [(own_prefix, own_guards)]

    next_visited = _visited | {router_key}
    resolved: list[tuple[str, list[str]]] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()

    for edge in edges:
        if edge.parent_key in next_visited:
            continue
        parent_mounts = _resolve_mounts(edge.parent_key, router_infos, include_edges, next_visited)
        for p_prefix, p_guards in parent_mounts:
            full_prefix = _join_paths(p_prefix, edge.mount_prefix, own_prefix)
            combined_guards = list(dict.fromkeys(p_guards + edge.mount_dependencies + own_guards))
            dedup_key = (full_prefix, tuple(combined_guards))
            if dedup_key not in seen:
                seen.add(dedup_key)
                resolved.append((full_prefix, combined_guards))

    return resolved or [(own_prefix, own_guards)]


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
    file_path: str,
    consts: dict[str, str],
    parsed_files: dict[str, _ParsedFile],
    router_infos: dict[_RouterKey, _RouterInfo],
    include_edges: dict[_RouterKey, list[_IncludeEdge]],
    scope_path: str = "",
) -> list[dict[str, Any]]:
    if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
        return []

    attr = dec.func.attr.lower()
    owner_node = dec.func.value
    owner = _safe_unparse(owner_node) or ""
    route_path: str | None = _extract_const_str(dec.args[0], consts) if dec.args else None
    methods: list[str] = []
    status_code: int | None = None
    dep_guards: list[str] = []

    if attr in _HTTP_METHODS:
        methods = [attr.upper()]
    elif attr in {"route", "api_route"}:
        methods = ["GET"]
        for kw in dec.keywords:
            if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                extracted = [_extract_const_str(elt, consts) for elt in kw.value.elts]
                methods = [m.upper() for m in extracted if m]
    else:
        return []

    for kw in dec.keywords:
        if kw.arg == "status_code":
            status_code = _extract_status_code(kw.value)
        elif kw.arg == "dependencies":
            dep_guards.extend(_extract_depends_calls(kw.value))
        elif kw.arg == "path" and route_path is None:
            route_path = _extract_const_str(kw.value, consts)

    if route_path is None:
        return []

    owner_key = _resolve_owner_key(owner_node, file_path, parsed_files, scope_path=scope_path)
    mounts = _resolve_mounts(owner_key, router_infos, include_edges)

    results: list[dict[str, Any]] = []
    for prefix, router_guards in mounts:
        full_path = _join_paths(prefix, route_path)
        combined_guards = list(dict.fromkeys(router_guards + dep_guards))
        for method in methods:
            results.append(
                {
                    "method": method,
                    "path": full_path,
                    "raw_path": route_path,
                    "owner": owner,
                    "status_code": status_code,
                    "auth_guards": combined_guards,
                }
            )
    return results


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


def _visit_imperative_route(
    call: ast.Call,
    pf: _ParsedFile,
    local_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    parsed_files: dict[str, _ParsedFile],
    router_infos: dict[_RouterKey, _RouterInfo],
    include_edges: dict[_RouterKey, list[_IncludeEdge]],
    facts: list[GroundTruthFact],
    scope_path: str = "",
) -> None:
    """Extract Flask ``add_url_rule`` and FastAPI/Starlette ``add_api_route`` calls."""
    if not isinstance(call.func, ast.Attribute):
        return
    attr = call.func.attr
    if attr not in {"add_url_rule", "add_api_route"}:
        return

    owner_node = call.func.value
    owner = _safe_unparse(owner_node) or ""
    route_path: str | None = None
    view_func_node: ast.AST | None = None
    methods: list[str] = ["GET"]
    status_code: int | None = None
    call_guards: list[str] = []

    if attr == "add_url_rule":
        if call.args:
            route_path = _extract_const_str(call.args[0], pf.consts)
        if len(call.args) >= 3:
            view_func_node = call.args[2]
        for kw in call.keywords:
            if kw.arg == "rule" and route_path is None:
                route_path = _extract_const_str(kw.value, pf.consts)
            elif kw.arg == "view_func":
                view_func_node = kw.value
            elif kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                extracted = [_extract_const_str(elt, pf.consts) for elt in kw.value.elts]
                methods = [m.upper() for m in extracted if m] or ["GET"]
    else:  # add_api_route
        if call.args:
            route_path = _extract_const_str(call.args[0], pf.consts)
        if len(call.args) >= 2:
            view_func_node = call.args[1]
        for kw in call.keywords:
            if kw.arg == "path" and route_path is None:
                route_path = _extract_const_str(kw.value, pf.consts)
            elif kw.arg == "endpoint":
                view_func_node = kw.value
            elif kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                extracted = [_extract_const_str(elt, pf.consts) for elt in kw.value.elts]
                methods = [m.upper() for m in extracted if m] or ["GET"]
            elif kw.arg == "status_code":
                status_code = _extract_status_code(kw.value)
            elif kw.arg == "dependencies":
                call_guards.extend(_extract_depends_calls(kw.value))

    if route_path is None:
        return

    handler_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    if isinstance(view_func_node, ast.Name):
        handler_node = local_funcs.get(view_func_node.id) or pf.funcs.get(view_func_node.id)

    line_start = call.lineno
    line_end = call.end_lineno or call.lineno
    if handler_node is not None:
        handler_name = handler_node.name
        params, param_auth_guards = _extract_params(handler_node)
        return_type = _safe_unparse(handler_node.returns)
        is_async = isinstance(handler_node, ast.AsyncFunctionDef)
        snippet = _slice_lines(pf.source, handler_node.lineno, handler_node.end_lineno or handler_node.lineno)
    else:
        handler_name = _safe_unparse(view_func_node) or ""
        params = []
        param_auth_guards = []
        return_type = None
        is_async = False
        snippet = _slice_lines(pf.source, line_start, line_end)

    owner_key = _resolve_owner_key(owner_node, pf.file_path, parsed_files, scope_path=scope_path)
    mounts = _resolve_mounts(owner_key, router_infos, include_edges)
    status_codes = [status_code] if status_code is not None else []

    for prefix, router_guards in mounts:
        full_path = _join_paths(prefix, route_path)
        all_guards = list(dict.fromkeys(router_guards + call_guards + param_auth_guards))
        for method in methods:
            route_key = f"{method} {full_path}"
            facts.append(
                GroundTruthFact(
                    fact_id=_make_fact_id("route", pf.file_path, route_key, line_start),
                    kind="route",
                    key=route_key,
                    file_path=pf.file_path,
                    line_start=line_start,
                    line_end=line_end,
                    attributes={
                        "method": method,
                        "path": full_path,
                        "raw_path": route_path,
                        "owner": owner,
                        "handler": handler_name,
                        "status_code": status_code,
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
                        fact_id=_make_fact_id("auth_guard", pf.file_path, auth_key, line_start),
                        kind="auth_guard",
                        key=auth_key,
                        file_path=pf.file_path,
                        line_start=line_start,
                        line_end=line_end,
                        attributes={
                            "method": method,
                            "path": full_path,
                            "handler": handler_name,
                            "auth_guards": all_guards,
                        },
                        snippet=f"{route_key} guarded by {', '.join(all_guards)}",
                    )
                )


def _visit_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    pf: _ParsedFile,
    class_name: str | None,
    parsed_files: dict[str, _ParsedFile],
    router_infos: dict[_RouterKey, _RouterInfo],
    include_edges: dict[_RouterKey, list[_IncludeEdge]],
    facts: list[GroundTruthFact],
    scope_path: str = "",
) -> None:
    file_path = pf.file_path
    source = pf.source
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
        route_infos = _parse_route_decorator(
            dec,
            file_path,
            pf.consts,
            parsed_files,
            router_infos,
            include_edges,
            scope_path=scope_path,
        )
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
    pf: _ParsedFile,
    class_name: str | None,
    local_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    parsed_files: dict[str, _ParsedFile],
    router_infos: dict[_RouterKey, _RouterInfo],
    include_edges: dict[_RouterKey, list[_IncludeEdge]],
    facts: list[GroundTruthFact],
    scope_path: str = "",
) -> None:
    """Recursively visit functions, classes, and routes including inside factories and control blocks."""
    # Register functions in the current block so forward-or-same-scope imperative routes resolve them
    scope_funcs = dict(local_funcs)
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope_funcs[node.name] = node

    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_function(
                node, pf, class_name, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
            )
            # Recurse into function bodies so factory functions (e.g. create_app())
            # and nested route handlers are discovered with accurate line numbers.
            child_scope = f"{scope_path}.{node.name}" if scope_path else node.name
            _walk_statements(
                node.body,
                pf,
                None,
                scope_funcs,
                parsed_files,
                router_infos,
                include_edges,
                facts,
                scope_path=child_scope,
            )
        elif isinstance(node, ast.ClassDef):
            child_scope = f"{scope_path}.{node.name}" if scope_path else node.name
            _walk_statements(
                node.body,
                pf,
                node.name,
                scope_funcs,
                parsed_files,
                router_infos,
                include_edges,
                facts,
                scope_path=child_scope,
            )
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            _visit_imperative_route(
                node.value, pf, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
            )
        elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            _walk_statements(
                node.body, pf, class_name, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
            )
            _walk_statements(
                node.orelse, pf, class_name, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
            )
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            _walk_statements(
                node.body, pf, class_name, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
            )
        elif isinstance(node, ast.Try):
            _walk_statements(
                node.body, pf, class_name, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
            )
            for handler in node.handlers:
                _walk_statements(
                    handler.body, pf, class_name, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
                )
            _walk_statements(
                node.orelse, pf, class_name, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
            )
            _walk_statements(
                node.finalbody, pf, class_name, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
            )
        elif hasattr(ast, "TryStar") and isinstance(node, ast.TryStar):
            _walk_statements(
                node.body, pf, class_name, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
            )
            for handler in node.handlers:
                _walk_statements(
                    handler.body, pf, class_name, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
                )
            _walk_statements(
                node.orelse, pf, class_name, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
            )
            _walk_statements(
                node.finalbody, pf, class_name, scope_funcs, parsed_files, router_infos, include_edges, facts, scope_path=scope_path
            )


def extract_python_facts(python_files: dict[str, str]) -> list[GroundTruthFact]:
    """Extract symbols, routes, and auth guards from a mapping of relpath -> Python source."""
    facts: list[GroundTruthFact] = []
    parsed_files: dict[str, _ParsedFile] = {}
    alias_to_files: dict[str, list[str]] = {}

    # Pass 1a: Parse every file and build module alias index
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

        consts = _collect_string_consts(tree)
        parsed_files[file_path] = _ParsedFile(
            file_path=file_path,
            source=source,
            tree=tree,
            consts=consts,
        )
        for alias in _module_aliases_for_path(file_path):
            bucket = alias_to_files.setdefault(alias, [])
            if file_path not in bucket:
                bucket.append(file_path)

    # Pass 1b: Resolve imports across the repo
    for file_path, pf in parsed_files.items():
        pf.imports = _collect_imports(file_path, pf.tree, alias_to_files)

    # Pass 1c: Collect all routers/blueprints and cross-file include/register edges
    router_infos, include_edges = _collect_repo_routers_and_edges(parsed_files)

    # Pass 2: Walk statements in every parsed file with resolved repo-wide router context
    for pf in parsed_files.values():
        _walk_statements(pf.tree.body, pf, None, pf.funcs, parsed_files, router_infos, include_edges, facts)
    return facts
