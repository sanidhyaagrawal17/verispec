"""Deterministic SQL DDL extractor for CREATE TABLE and CREATE [UNIQUE] INDEX."""

from __future__ import annotations

import ast
import hashlib
import re
from typing import Any

from verispec.schemas import GroundTruthFact

_COMMENT_LINE_RE = re.compile(r"--[^\n]*")
_COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)

_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:[\w\"`]+\.)?([\"`\w]+)\s*\(",
    re.IGNORECASE,
)
_CREATE_INDEX_RE = re.compile(
    r"CREATE\s+(UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?"
    r"([\"`\w]+)\s+ON\s+(?:[\w\"`]+\.)?([\"`\w]+)\s*(?:USING\s+\w+\s*)?\(([^)]+)\)",
    re.IGNORECASE,
)
_FK_CLAUSE_RE = re.compile(
    r"FOREIGN\s+KEY\s*\(([^)]+)\)\s*REFERENCES\s+(?:[\w\"`]+\.)?([\"`\w]+)\s*\(([^)]+)\)",
    re.IGNORECASE,
)
_PK_CLAUSE_RE = re.compile(r"PRIMARY\s+KEY\s*\(([^)]+)\)", re.IGNORECASE)
_UNIQUE_CLAUSE_RE = re.compile(r"UNIQUE\s*\(([^)]+)\)", re.IGNORECASE)


def _strip_ident(name: str) -> str:
    return name.strip().strip('"`[]').lower()


def _make_fact_id(kind: str, file_path: str, key: str) -> str:
    digest = hashlib.sha256(f"{kind}:{file_path}:{key}".encode("utf-8")).hexdigest()[:10]
    return f"{kind}:{digest}"


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_balanced_parens(text: str, open_idx: int) -> tuple[str, int] | None:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i
    return None


def _line_of_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, max(0, offset)) + 1


def _strip_comments(sql_ddl: str) -> str:
    no_block = _COMMENT_BLOCK_RE.sub(lambda m: "\n" * m.group(0).count("\n"), sql_ddl)
    return _COMMENT_LINE_RE.sub("", no_block)


def extract_sql_facts(sql_ddl: str, file_path: str = "schema.sql") -> list[GroundTruthFact]:
    """Extract tables, columns, constraints, and indexes from SQL DDL."""
    if not sql_ddl or not sql_ddl.strip():
        return []

    cleaned = _strip_comments(sql_ddl)
    facts: list[GroundTruthFact] = []

    # Parse CREATE TABLE statements
    for match in _CREATE_TABLE_RE.finditer(cleaned):
        table_name = _strip_ident(match.group(1))
        open_paren = match.end() - 1
        extracted = _extract_balanced_parens(cleaned, open_paren)
        if extracted is None:
            continue
        body, close_paren = extracted
        line_start = _line_of_offset(cleaned, match.start())
        line_end = _line_of_offset(cleaned, close_paren)

        columns: dict[str, dict[str, Any]] = {}
        primary_keys: list[str] = []
        foreign_keys: list[dict[str, str]] = []
        unique_constraints: list[list[str]] = []

        for item in _split_top_level_commas(body):
            upper = item.upper().lstrip()
            if upper.startswith(("CONSTRAINT ", "PRIMARY KEY", "FOREIGN KEY", "UNIQUE ", "UNIQUE(", "CHECK ", "CHECK(")):
                pk_m = _PK_CLAUSE_RE.search(item)
                if pk_m:
                    primary_keys.extend(_strip_ident(c) for c in pk_m.group(1).split(",") if c.strip())
                fk_m = _FK_CLAUSE_RE.search(item)
                if fk_m:
                    local_cols = [_strip_ident(c) for c in fk_m.group(1).split(",") if c.strip()]
                    ref_table = _strip_ident(fk_m.group(2))
                    ref_cols = [_strip_ident(c) for c in fk_m.group(3).split(",") if c.strip()]
                    for lc, rc in zip(local_cols, ref_cols):
                        foreign_keys.append(
                            {"column": lc, "references_table": ref_table, "references_column": rc}
                        )
                uq_m = _UNIQUE_CLAUSE_RE.search(item)
                if uq_m and not upper.startswith("PRIMARY KEY"):
                    unique_constraints.append(
                        [_strip_ident(c) for c in uq_m.group(1).split(",") if c.strip()]
                    )
                continue

            col_match = re.match(r"^([\"`\w]+)\s+([A-Za-z0-9_]+(?:\s*\([^)]*\))?)(.*)$", item, re.DOTALL)
            if not col_match:
                continue
            col_name = _strip_ident(col_match.group(1))
            col_type = col_match.group(2).strip().upper()
            rest = col_match.group(3) or ""
            rest_upper = rest.upper()

            is_pk = "PRIMARY KEY" in rest_upper
            is_not_null = "NOT NULL" in rest_upper or is_pk
            is_unique = "UNIQUE" in rest_upper

            if is_pk and col_name not in primary_keys:
                primary_keys.append(col_name)
            if is_unique:
                unique_constraints.append([col_name])

            ref_m = re.search(
                r"REFERENCES\s+(?:[\w\"`]+\.)?([\"`\w]+)\s*\(([^)]+)\)", rest, re.IGNORECASE
            )
            if ref_m:
                foreign_keys.append(
                    {
                        "column": col_name,
                        "references_table": _strip_ident(ref_m.group(1)),
                        "references_column": _strip_ident(ref_m.group(2)),
                    }
                )

            columns[col_name] = {
                "type": col_type,
                "not_null": is_not_null,
                "primary_key": is_pk,
                "unique": is_unique,
            }

        col_summary = ", ".join(
            f"{name} {meta['type']}"
            + (" PK" if meta["primary_key"] else "")
            + (" NOT NULL" if meta["not_null"] and not meta["primary_key"] else "")
            + (" UNIQUE" if meta["unique"] else "")
            for name, meta in columns.items()
        )
        snippet = f"CREATE TABLE {table_name} ({col_summary})"

        facts.append(
            GroundTruthFact(
                fact_id=_make_fact_id("sql_table", file_path, table_name),
                kind="sql_table",
                key=table_name,
                file_path=file_path,
                line_start=line_start,
                line_end=line_end,
                attributes={
                    "table": table_name,
                    "columns": columns,
                    "column_names": list(columns.keys()),
                    "primary_keys": primary_keys,
                    "foreign_keys": foreign_keys,
                    "unique_constraints": unique_constraints,
                },
                snippet=snippet,
            )
        )

    # Parse CREATE [UNIQUE] INDEX statements
    for match in _CREATE_INDEX_RE.finditer(cleaned):
        is_unique = bool(match.group(1))
        index_name = _strip_ident(match.group(2))
        table_name = _strip_ident(match.group(3))
        raw_cols = match.group(4)
        columns = [
            _strip_ident(col.split()[0])
            for col in _split_top_level_commas(raw_cols)
            if col.strip()
        ]
        line_start = _line_of_offset(cleaned, match.start())
        unique_kw = "UNIQUE " if is_unique else ""
        snippet = f"CREATE {unique_kw}INDEX {index_name} ON {table_name} ({', '.join(columns)})"

        facts.append(
            GroundTruthFact(
                fact_id=_make_fact_id("sql_index", file_path, index_name),
                kind="sql_index",
                key=index_name,
                file_path=file_path,
                line_start=line_start,
                line_end=line_start,
                attributes={
                    "index_name": index_name,
                    "table": table_name,
                    "columns": columns,
                    "unique": is_unique,
                },
                snippet=snippet,
            )
        )

    return facts


_DYNAMIC_PLACEHOLDER = "__verispec_dyn__"
_SQL_DDL_HINT_RE = re.compile(
    r"CREATE\s+TABLE\s+|CREATE\s+(?:UNIQUE\s+)?INDEX\s+",
    re.IGNORECASE,
)
_SQL_VALID_START_RE = re.compile(
    r"^\s*(?:CREATE|DROP|ALTER|PRAGMA|BEGIN|WITH|INSERT|SELECT|UPDATE|DELETE)\b",
    re.IGNORECASE,
)
_SQL_EXEC_METHODS = frozenset({"execute", "executescript", "executemany"})
_SQL_KEYWORD_ARGS = ("sql", "statement")


def _looks_like_sql_script(sql_text: str) -> bool:
    """Return True if stripped SQL text starts with a valid SQL statement header."""
    cleaned = _strip_comments(sql_text).strip()
    if not cleaned:
        return False
    return bool(_SQL_VALID_START_RE.match(cleaned))


def _resolve_sql_expr(
    node: ast.AST,
    const_strings: dict[str, str],
    *,
    allow_joined_str: bool = True,
) -> str | None:
    """Resolve a Python AST expression into a SQL string if statically determinable."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value

    if isinstance(node, ast.Name):
        return const_strings.get(node.id)

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _resolve_sql_expr(node.left, const_strings, allow_joined_str=allow_joined_str)
        right = _resolve_sql_expr(node.right, const_strings, allow_joined_str=allow_joined_str)
        if left is not None and right is not None:
            return left + right
        return None

    if isinstance(node, ast.Call):
        func = node.func
        # Support "\n".join([...]) of string constants
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "join"
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], (ast.List, ast.Tuple))
        ):
            sep = _resolve_sql_expr(func.value, const_strings, allow_joined_str=allow_joined_str)
            if sep is None:
                return None
            parts: list[str] = []
            for elt in node.args[0].elts:
                resolved = _resolve_sql_expr(elt, const_strings, allow_joined_str=allow_joined_str)
                if resolved is None:
                    return None
                parts.append(resolved)
            return sep.join(parts)

        # Support textwrap.dedent("...") / dedent("...")
        if len(node.args) == 1 and not node.keywords:
            if (isinstance(func, ast.Name) and func.id == "dedent") or (
                isinstance(func, ast.Attribute) and func.attr == "dedent"
            ):
                return _resolve_sql_expr(
                    node.args[0], const_strings, allow_joined_str=allow_joined_str
                )
        return None

    if allow_joined_str and isinstance(node, ast.JoinedStr):
        buf: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                buf.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                resolved = _resolve_sql_expr(
                    value.value, const_strings, allow_joined_str=False
                )
                buf.append(resolved if resolved is not None else _DYNAMIC_PLACEHOLDER)
            else:
                buf.append(_DYNAMIC_PLACEHOLDER)
        return "".join(buf)

    return None


def _is_sql_exec_call(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr in _SQL_EXEC_METHODS or func.attr == "text"
    if isinstance(func, ast.Name):
        return func.id == "text"
    return False


def _extract_sql_call_arg(node: ast.Call) -> ast.AST | None:
    if node.args:
        return node.args[0]
    for kw in node.keywords:
        if kw.arg in _SQL_KEYWORD_ARGS:
            return kw.value
    return None


def extract_inline_sql_facts(python_files: dict[str, str]) -> list[GroundTruthFact]:
    """Extract inline SQLite/SQL DDL facts from Python AST nodes (excluding docstrings/comments)."""
    facts: list[GroundTruthFact] = []
    seen_keys: set[tuple[str, str]] = set()

    for file_path, source in python_files.items():
        if not source or not source.strip():
            continue
        try:
            tree = ast.parse(source, filename=file_path)
        except SyntaxError:
            # ast_extractor already emits python_parse_error for invalid files.
            continue

        total_lines = max(1, source.count("\n") + 1)

        # Build per-file constant string table from Assign / AnnAssign (2 passes for composition).
        assignments: list[tuple[str, ast.AST, int]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name):
                    assignments.append((target.id, node.value, node.lineno))
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if isinstance(node.target, ast.Name):
                    assignments.append((node.target.id, node.value, node.lineno))

        const_strings: dict[str, str] = {}
        const_linenos: dict[str, int] = {}
        for _ in range(2):
            for name, val_node, lineno in assignments:
                resolved = _resolve_sql_expr(val_node, const_strings, allow_joined_str=False)
                if resolved is not None and name not in const_strings:
                    const_strings[name] = resolved
                    const_linenos[name] = lineno

        candidates: list[tuple[str, int]] = []
        seen_candidate_texts: set[str] = set()

        # Pass A: SQL execution calls (*.execute, *.executescript, *.executemany, [sa.]text)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not _is_sql_exec_call(node):
                continue
            arg_node = _extract_sql_call_arg(node)
            if arg_node is None:
                continue
            sql_text = _resolve_sql_expr(arg_node, const_strings, allow_joined_str=True)
            if not sql_text or not _SQL_DDL_HINT_RE.search(sql_text):
                continue
            if not _looks_like_sql_script(sql_text):
                continue
            norm = sql_text.strip()
            if norm in seen_candidate_texts:
                continue
            seen_candidate_texts.add(norm)
            if isinstance(arg_node, ast.Name) and arg_node.id in const_linenos:
                py_lineno = const_linenos[arg_node.id]
            else:
                py_lineno = getattr(arg_node, "lineno", node.lineno)
            candidates.append((sql_text, py_lineno))

        # Pass B: Variable assignments whose RHS resolves to DDL (skips already-seen SQL text)
        for name, val_node, lineno in assignments:
            sql_text = const_strings.get(name)
            if sql_text is None:
                sql_text = _resolve_sql_expr(val_node, const_strings, allow_joined_str=True)
            if not sql_text or not _SQL_DDL_HINT_RE.search(sql_text):
                continue
            if not _looks_like_sql_script(sql_text):
                continue
            norm = sql_text.strip()
            if norm in seen_candidate_texts:
                continue
            seen_candidate_texts.add(norm)
            candidates.append((sql_text, getattr(val_node, "lineno", lineno)))

        # Parse each SQL candidate and shift line numbers to Python source lines.
        for sql_text, py_lineno in candidates:
            extracted = extract_sql_facts(sql_text, file_path=file_path)
            for fact in extracted:
                if _DYNAMIC_PLACEHOLDER in fact.key.lower():
                    continue
                table_attr = str(fact.attributes.get("table", "")).lower()
                if _DYNAMIC_PLACEHOLDER in table_attr:
                    continue

                attrs = dict(fact.attributes)
                snippet = fact.snippet
                if fact.kind == "sql_table":
                    raw_cols = attrs.get("columns", {})
                    clean_cols = {
                        k: v for k, v in raw_cols.items() if _DYNAMIC_PLACEHOLDER not in k.lower()
                    }
                    clean_pks = [
                        c for c in attrs.get("primary_keys", []) if _DYNAMIC_PLACEHOLDER not in c.lower()
                    ]
                    clean_fks = [
                        fk
                        for fk in attrs.get("foreign_keys", [])
                        if not any(
                            _DYNAMIC_PLACEHOLDER in str(fk.get(field, "")).lower()
                            for field in ("column", "references_table", "references_column")
                        )
                    ]
                    clean_uniques = [
                        uq
                        for uq in attrs.get("unique_constraints", [])
                        if not any(_DYNAMIC_PLACEHOLDER in c.lower() for c in uq)
                    ]
                    if (
                        len(clean_cols) != len(raw_cols)
                        or len(clean_pks) != len(attrs.get("primary_keys", []))
                        or len(clean_fks) != len(attrs.get("foreign_keys", []))
                        or len(clean_uniques) != len(attrs.get("unique_constraints", []))
                    ):
                        attrs["columns"] = clean_cols
                        attrs["column_names"] = list(clean_cols.keys())
                        attrs["primary_keys"] = clean_pks
                        attrs["foreign_keys"] = clean_fks
                        attrs["unique_constraints"] = clean_uniques
                        col_summary = ", ".join(
                            f"{name} {meta['type']}"
                            + (" PK" if meta["primary_key"] else "")
                            + (" NOT NULL" if meta["not_null"] and not meta["primary_key"] else "")
                            + (" UNIQUE" if meta["unique"] else "")
                            for name, meta in clean_cols.items()
                        )
                        snippet = f"CREATE TABLE {fact.key} ({col_summary})"
                elif fact.kind == "sql_index":
                    raw_idx_cols = attrs.get("columns", [])
                    clean_idx_cols = [
                        c for c in raw_idx_cols if _DYNAMIC_PLACEHOLDER not in c.lower()
                    ]
                    if not clean_idx_cols:
                        continue
                    if len(clean_idx_cols) != len(raw_idx_cols):
                        attrs["columns"] = clean_idx_cols
                        unique_kw = "UNIQUE " if attrs.get("unique") else ""
                        snippet = (
                            f"CREATE {unique_kw}INDEX {fact.key} ON {attrs.get('table', '')} "
                            f"({', '.join(clean_idx_cols)})"
                        )

                dedupe_key = (fact.kind, fact.key.lower())
                if dedupe_key in seen_keys:
                    continue
                seen_keys.add(dedupe_key)

                shifted_start = min(total_lines, max(1, py_lineno + (fact.line_start - 1)))
                shifted_end = min(total_lines, max(shifted_start, py_lineno + (fact.line_end - 1)))
                facts.append(
                    fact.model_copy(
                        update={
                            "fact_id": _make_fact_id(fact.kind, file_path, fact.key),
                            "line_start": shifted_start,
                            "line_end": shifted_end,
                            "attributes": attrs,
                            "snippet": snippet,
                        }
                    )
                )

    return facts
