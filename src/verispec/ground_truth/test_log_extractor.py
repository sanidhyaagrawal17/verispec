"""Pytest summary log and unified git diff ground-truth extractors."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from verispec.schemas import GroundTruthFact

_COUNT_PATTERN = re.compile(
    r"\b(\d+)\s+(passed|failed|skipped|errors?|xfailed|xpassed|warnings?)\b",
    re.IGNORECASE,
)
_COV_PATTERN = re.compile(r"^TOTAL\s+\d+\s+\d+\s+(?:\d+\s+\d+\s+)?(\d+)%", re.MULTILINE)
_COV_INLINE_RE = re.compile(r"(?:coverage|TOTAL)[^\n]*?(\d+(?:\.\d+)?)%", re.IGNORECASE)
_DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.MULTILINE)
_DIFF_PLUS_RE = re.compile(r"^\+\+\+ b/(.+?)$", re.MULTILINE)
_FUNC_DEF_RE = re.compile(r"^([+-])\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")


def _make_fact_id(kind: str, file_path: str, key: str) -> str:
    digest = hashlib.sha256(f"{kind}:{file_path}:{key}".encode("utf-8")).hexdigest()[:10]
    return f"{kind}:{digest}"


def extract_pytest_facts(pytest_log: str, file_path: str = "pytest.log") -> list[GroundTruthFact]:
    """Extract deterministic pytest summary counts and coverage percentage."""
    if not pytest_log or not pytest_log.strip():
        return []

    summary_line = ""
    for line in reversed(pytest_log.splitlines()):
        stripped = line.strip()
        if re.search(r"\b\d+\s+(passed|failed|error|errors|skipped)\b", stripped, re.IGNORECASE):
            summary_line = stripped
            break

    counts: dict[str, int] = {
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "errors": 0,
    }
    found_any = False

    target_text = summary_line or pytest_log
    for num_str, label in _COUNT_PATTERN.findall(target_text):
        key = label.lower()
        val = int(num_str)
        if key == "error":
            key = "errors"
        if key in counts:
            counts[key] = val
            found_any = True

    coverage_pct: float | None = None
    cov_m = _COV_PATTERN.search(pytest_log)
    if cov_m:
        coverage_pct = float(cov_m.group(1))
    else:
        cov_inline = _COV_INLINE_RE.search(pytest_log)
        if cov_inline:
            coverage_pct = float(cov_inline.group(1))

    if not found_any and coverage_pct is None:
        return []

    attrs: dict[str, Any] = {
        **counts,
        "total": counts["passed"] + counts["failed"] + counts["skipped"] + counts["errors"],
        "coverage_pct": coverage_pct,
    }

    parts = [
        f"{counts['passed']} passed",
        f"{counts['failed']} failed",
        f"{counts['skipped']} skipped",
        f"{counts['errors']} errors",
    ]
    if coverage_pct is not None:
        parts.append(f"coverage={coverage_pct:.1f}%")

    return [
        GroundTruthFact(
            fact_id=_make_fact_id("pytest_summary", file_path, "pytest_summary"),
            kind="pytest_summary",
            key="pytest_summary",
            file_path=file_path,
            line_start=1,
            line_end=max(1, len(pytest_log.splitlines())),
            attributes=attrs,
            snippet="pytest summary: " + ", ".join(parts),
        )
    ]


def extract_git_diff_facts(git_diff: str, file_path: str = "git.diff") -> list[GroundTruthFact]:
    """Extract changed files and added/removed function definitions from a unified git diff."""
    if not git_diff or not git_diff.strip():
        return []

    facts: list[GroundTruthFact] = []
    chunks = re.split(r"(?=^diff --git )", git_diff, flags=re.MULTILINE)

    seen_files: set[str] = set()
    for chunk in chunks:
        if not chunk.strip():
            continue
        file_m = _DIFF_FILE_RE.search(chunk)
        if file_m:
            changed_file = file_m.group(2)
        else:
            plus_m = _DIFF_PLUS_RE.search(chunk)
            if not plus_m:
                continue
            changed_file = plus_m.group(1)

        if changed_file in seen_files or changed_file == "/dev/null":
            continue
        seen_files.add(changed_file)

        added_funcs: list[str] = []
        removed_funcs: list[str] = []
        additions = 0
        deletions = 0

        for line in chunk.splitlines():
            if line.startswith("+++") or line.startswith("---"):
                continue
            if line.startswith("+"):
                additions += 1
            elif line.startswith("-"):
                deletions += 1
            fm = _FUNC_DEF_RE.match(line)
            if fm:
                sign, func_name = fm.group(1), fm.group(2)
                if sign == "+" and func_name not in added_funcs:
                    added_funcs.append(func_name)
                elif sign == "-" and func_name not in removed_funcs:
                    removed_funcs.append(func_name)

        snippet_parts = [f"diff {changed_file} (+{additions}/-{deletions})"]
        if added_funcs:
            snippet_parts.append(f"added_defs={added_funcs}")
        if removed_funcs:
            snippet_parts.append(f"removed_defs={removed_funcs}")

        facts.append(
            GroundTruthFact(
                fact_id=_make_fact_id("git_diff", file_path, changed_file),
                kind="git_diff",
                key=changed_file,
                file_path=changed_file,
                line_start=1,
                line_end=1,
                attributes={
                    "changed_file": changed_file,
                    "additions": additions,
                    "deletions": deletions,
                    "added_functions": added_funcs,
                    "removed_functions": removed_funcs,
                },
                snippet=" | ".join(snippet_parts),
            )
        )

    return facts


def extract_all_log_facts(pytest_log: str = "", git_diff: str = "") -> list[GroundTruthFact]:
    """Convenience wrapper extracting both pytest summary and git diff facts."""
    return extract_pytest_facts(pytest_log) + extract_git_diff_facts(git_diff)
