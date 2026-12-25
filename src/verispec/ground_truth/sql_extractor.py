"""Deterministic SQL DDL extractor for CREATE TABLE and CREATE [UNIQUE] INDEX."""

from __future__ import annotations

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
