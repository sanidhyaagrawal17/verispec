"""NetworkX ground-truth knowledge graph and k-hop Context-Cone Slicer."""

from __future__ import annotations

import math
import re
import time
from collections import deque

import networkx as nx

from verispec.ground_truth.ast_extractor import extract_python_facts
from verispec.ground_truth.openapi_extractor import extract_openapi_facts
from verispec.ground_truth.sql_extractor import extract_inline_sql_facts, extract_sql_facts
from verispec.ground_truth.test_log_extractor import extract_git_diff_facts, extract_pytest_facts
from verispec.schemas import ArtifactBundle, Claim, ClaimType, GroundTruthFact, SlicedContext

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_PATH_PARAM_RE = re.compile(r"\{[^}]+\}")
_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "returns",
    "return",
    "endpoint",
    "method",
    "table",
    "column",
    "index",
    "test",
    "tests",
    "status",
    "code",
    "api",
    "def",
    "async",
    "self",
    "cls",
    "none",
    "true",
    "false",
    "passed",
    "failed",
}


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return math.ceil(len(text) / 4)


def _normalize_path(path: str) -> str:
    norm = path.strip()
    if not norm.startswith("/"):
        norm = "/" + norm
    if len(norm) > 1:
        norm = norm.rstrip("/")
    return _PATH_PARAM_RE.sub("{}", norm).lower()


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text) if len(t) >= 3 and t.lower() not in _STOPWORDS}


def _format_fact(fact: GroundTruthFact) -> str:
    return f"[{fact.fact_id}] ({fact.kind}) {fact.file_path}:{fact.line_start} {fact.key}\n{fact.snippet}"


class GroundTruthGraph:
    """Directed graph linking artifact files to extracted ground-truth facts and cross-links."""

    def __init__(self, bundle: ArtifactBundle) -> None:
        self.bundle = bundle
        self.graph: nx.DiGraph = nx.DiGraph()
        self.facts: dict[str, GroundTruthFact] = {}
        self._extract_and_build()

    @classmethod
    def from_facts(
        cls, facts: list[GroundTruthFact], repo_id: str = "custom"
    ) -> "GroundTruthGraph":
        obj = cls.__new__(cls)
        obj.bundle = ArtifactBundle(repo_id=repo_id)
        obj.graph = nx.DiGraph()
        obj.facts = {f.fact_id: f for f in facts}
        obj._populate_graph()
        return obj

    def _extract_and_build(self) -> None:
        all_facts: list[GroundTruthFact] = []
        all_facts.extend(extract_python_facts(self.bundle.python_files))
        all_facts.extend(extract_openapi_facts(self.bundle.openapi_yaml))
        sql_facts = extract_sql_facts(self.bundle.sql_ddl)
        all_facts.extend(sql_facts)
        seen_sql_keys = {(f.kind, f.key.lower()) for f in sql_facts}
        for fact in extract_inline_sql_facts(self.bundle.python_files):
            if (fact.kind, fact.key.lower()) not in seen_sql_keys:
                all_facts.append(fact)
                seen_sql_keys.add((fact.kind, fact.key.lower()))
        all_facts.extend(extract_pytest_facts(self.bundle.pytest_log))
        all_facts.extend(extract_git_diff_facts(self.bundle.git_diff))
        self.facts = {f.fact_id: f for f in all_facts}
        self._populate_graph()

    def _populate_graph(self) -> None:
        routes: list[GroundTruthFact] = []
        openapi_endpoints: list[GroundTruthFact] = []
        symbols: list[GroundTruthFact] = []
        tables: dict[str, GroundTruthFact] = {}
        indexes: list[GroundTruthFact] = []
        auth_guards: list[GroundTruthFact] = []
        diffs: list[GroundTruthFact] = []

        for fid, fact in self.facts.items():
            file_node = f"file:{fact.file_path}"
            if file_node not in self.graph:
                self.graph.add_node(file_node, node_type="file", path=fact.file_path)
            self.graph.add_node(fid, node_type="fact", kind=fact.kind, key=fact.key)
            self.graph.add_edge(file_node, fid, relation="contains")

            if fact.kind == "route":
                routes.append(fact)
            elif fact.kind == "openapi_endpoint":
                openapi_endpoints.append(fact)
            elif fact.kind == "python_symbol":
                symbols.append(fact)
            elif fact.kind == "sql_table":
                tables[fact.attributes.get("table", fact.key).lower()] = fact
            elif fact.kind == "sql_index":
                indexes.append(fact)
            elif fact.kind == "auth_guard":
                auth_guards.append(fact)
            elif fact.kind == "git_diff":
                diffs.append(fact)

        # Cross-link: route <-> python handler symbol
        sym_by_file_and_name: dict[tuple[str, str], str] = {
            (s.file_path, s.key): s.fact_id for s in symbols
        }
        for route in routes:
            handler = route.attributes.get("handler", "")
            sym_id = sym_by_file_and_name.get((route.file_path, handler))
            if sym_id:
                self.graph.add_edge(route.fact_id, sym_id, relation="handled_by")
                self.graph.add_edge(sym_id, route.fact_id, relation="handles_route")

        # Cross-link: route <-> auth_guard
        auth_by_route_key: dict[tuple[str, str], list[str]] = {}
        for guard in auth_guards:
            key = (guard.attributes.get("method", "").upper(), _normalize_path(guard.attributes.get("path", "")))
            auth_by_route_key.setdefault(key, []).append(guard.fact_id)
        for route in routes:
            key = (route.attributes.get("method", "").upper(), _normalize_path(route.attributes.get("path", "")))
            for gid in auth_by_route_key.get(key, []):
                self.graph.add_edge(route.fact_id, gid, relation="guarded_by")
                self.graph.add_edge(gid, route.fact_id, relation="guards")

        # Cross-link: FastAPI/Flask route <-> OpenAPI endpoint
        oa_by_key: dict[tuple[str, str], list[str]] = {}
        for oa in openapi_endpoints:
            key = (oa.attributes.get("method", "").upper(), _normalize_path(oa.attributes.get("path", "")))
            oa_by_key.setdefault(key, []).append(oa.fact_id)

        for route in routes:
            key = (route.attributes.get("method", "").upper(), _normalize_path(route.attributes.get("path", "")))
            for oa_id in oa_by_key.get(key, []):
                self.graph.add_edge(route.fact_id, oa_id, relation="documented_by")
                self.graph.add_edge(oa_id, route.fact_id, relation="implemented_by")

        # Cross-link: SQL index <-> SQL table
        for idx in indexes:
            tbl = idx.attributes.get("table", "").lower()
            tbl_fact = tables.get(tbl)
            if tbl_fact:
                self.graph.add_edge(idx.fact_id, tbl_fact.fact_id, relation="indexes")
                self.graph.add_edge(tbl_fact.fact_id, idx.fact_id, relation="indexed_by")

        # Cross-link: Python symbol / route <-> referenced SQL table
        for sym in symbols:
            snippet_lower = sym.snippet.lower()
            sym_tokens = _tokenize(sym.snippet + " " + sym.key)
            for tbl_name, tbl_fact in tables.items():
                if not tbl_name:
                    continue
                if re.search(rf"\b{re.escape(tbl_name)}\b", snippet_lower):
                    self.graph.add_edge(sym.fact_id, tbl_fact.fact_id, relation="references_table")
                    self.graph.add_edge(tbl_fact.fact_id, sym.fact_id, relation="referenced_by")
                else:
                    cols = {c.lower() for c in tbl_fact.attributes.get("column_names", [])}
                    if len(cols) >= 2 and len(sym_tokens & cols) >= 2 and tbl_name in sym.file_path.lower():
                        self.graph.add_edge(sym.fact_id, tbl_fact.fact_id, relation="references_table")
                        self.graph.add_edge(tbl_fact.fact_id, sym.fact_id, relation="referenced_by")

        # Cross-link: git_diff <-> modified file symbols
        for diff in diffs:
            changed = diff.attributes.get("changed_file", "")
            affected_names = set(diff.attributes.get("added_functions", [])) | set(
                diff.attributes.get("removed_functions", [])
            )
            for sym in symbols:
                if sym.file_path == changed and (
                    not affected_names
                    or sym.attributes.get("name") in affected_names
                    or sym.key in affected_names
                ):
                    self.graph.add_edge(diff.fact_id, sym.fact_id, relation="modifies")
                    self.graph.add_edge(sym.fact_id, diff.fact_id, relation="modified_by")

    def full_context_text(self) -> str:
        return "\n\n".join(_format_fact(f) for f in self.facts.values())


class ContextConeSlicer:
    """Slices a GroundTruthGraph to the minimal k-hop fact cone needed for given claims."""

    def __init__(self, graph: GroundTruthGraph) -> None:
        self.gt_graph = graph
        self._full_text = graph.full_context_text()
        self._full_tokens = _estimate_tokens(self._full_text)

    def _match_seed_facts(self, claim: Claim) -> set[str]:
        seeds: set[str] = set()
        target = claim.target.strip()
        target_lower = target.lower()
        attrs = claim.attributes

        claim_method = str(attrs.get("method", "")).upper()
        claim_path = str(attrs.get("path", ""))
        if (not claim_method or not claim_path) and " " in target:
            parts = target.split(None, 1)
            if parts[0].upper() in {"GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"}:
                claim_method = claim_method or parts[0].upper()
                claim_path = claim_path or parts[1]
        norm_claim_path = _normalize_path(claim_path) if claim_path else ""

        claim_table = str(attrs.get("table", "")).lower()
        claim_column = str(attrs.get("column", "")).lower()
        if not claim_table and "." in target and claim.claim_type == ClaimType.DB_SCHEMA:
            tbl_part, col_part = target.split(".", 1)
            claim_table = tbl_part.lower()
            claim_column = claim_column or col_part.lower()

        claim_index = str(attrs.get("index_name", "")).lower()
        if not claim_index and claim.claim_type == ClaimType.DB_INDEX:
            claim_index = target_lower

        for fid, fact in self.gt_graph.facts.items():
            # Route / OpenAPI endpoint / Parameter / Response Status / Auth Guard matching
            if claim.claim_type in {
                ClaimType.ENDPOINT,
                ClaimType.PARAMETER,
                ClaimType.RESPONSE_STATUS,
                ClaimType.AUTH_GUARD,
            }:
                if fact.kind in {"route", "openapi_endpoint", "auth_guard"} and norm_claim_path:
                    f_method = str(fact.attributes.get("method", "")).upper()
                    f_path = _normalize_path(str(fact.attributes.get("path", "")))
                    if f_path == norm_claim_path and (not claim_method or f_method == claim_method):
                        seeds.add(fid)
                        continue
                if claim.claim_type == ClaimType.AUTH_GUARD and fact.kind == "openapi_security":
                    scheme = str(attrs.get("auth_scheme", target)).lower()
                    if scheme and scheme in fact.key.lower():
                        seeds.add(fid)
                        continue

            # Symbol signature matching
            if claim.claim_type == ClaimType.SYMBOL_SIGNATURE and fact.kind == "python_symbol":
                fkey_lower = fact.key.lower()
                fname_lower = str(fact.attributes.get("name", "")).lower()
                if target_lower == fkey_lower or target_lower == fname_lower or target_lower.endswith("." + fname_lower):
                    seeds.add(fid)
                    continue

            # DB schema matching
            if claim.claim_type == ClaimType.DB_SCHEMA and fact.kind == "sql_table":
                f_table = str(fact.attributes.get("table", fact.key)).lower()
                f_cols = {c.lower() for c in fact.attributes.get("column_names", [])}
                if claim_table and f_table == claim_table:
                    seeds.add(fid)
                    continue
                if target_lower == f_table:
                    seeds.add(fid)
                    continue
                if claim_column and claim_column in f_cols and (not claim_table or f_table == claim_table):
                    seeds.add(fid)
                    continue

            # DB index matching
            if claim.claim_type == ClaimType.DB_INDEX:
                if fact.kind == "sql_index":
                    f_idx = str(fact.attributes.get("index_name", fact.key)).lower()
                    f_tbl = str(fact.attributes.get("table", "")).lower()
                    if claim_index and f_idx == claim_index:
                        seeds.add(fid)
                        continue
                    if claim_table and f_tbl == claim_table:
                        seeds.add(fid)
                        continue
                elif fact.kind == "sql_table" and claim_table:
                    if str(fact.attributes.get("table", fact.key)).lower() == claim_table:
                        seeds.add(fid)
                        continue

            # Test metric matching
            if claim.claim_type == ClaimType.TEST_METRIC and fact.kind == "pytest_summary":
                seeds.add(fid)
                continue

        # Fallback: direct key substring match if structured match yielded nothing
        if not seeds and target_lower:
            for fid, fact in self.gt_graph.facts.items():
                if target_lower in fact.key.lower() or fact.key.lower() in target_lower:
                    seeds.add(fid)

        # Last-resort lexical fallback on claim text
        if not seeds:
            claim_tokens = _tokenize(claim.text + " " + claim.target)
            scored: list[tuple[int, str]] = []
            for fid, fact in self.gt_graph.facts.items():
                overlap = len(claim_tokens & _tokenize(fact.key + " " + fact.snippet))
                if overlap > 0:
                    scored.append((overlap, fid))
            scored.sort(reverse=True)
            for _, fid in scored[:3]:
                seeds.add(fid)

        return seeds

    def _expand_k_hops(self, seeds: set[str], max_hops: int) -> set[str]:
        """BFS over fact-to-fact cross-links only (avoids exploding via shared file hubs)."""
        visited: set[str] = set(seeds)
        queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
        g = self.gt_graph.graph

        while queue:
            node, depth = queue.popleft()
            if depth >= max_hops:
                continue
            neighbors = set(g.successors(node)) | set(g.predecessors(node))
            for nb in neighbors:
                if nb in visited:
                    continue
                if g.nodes[nb].get("node_type") != "fact":
                    continue
                visited.add(nb)
                queue.append((nb, depth + 1))

        return visited

    def slice_for_claims(self, claims: list[Claim], max_hops: int = 2) -> SlicedContext:
        t0 = time.perf_counter()

        seed_ids: set[str] = set()
        for claim in claims:
            seed_ids.update(self._match_seed_facts(claim))

        included_ids = sorted(self._expand_k_hops(seed_ids, max_hops=max_hops))
        included_facts = [self.gt_graph.facts[fid] for fid in included_ids if fid in self.gt_graph.facts]
        context_text = "\n\n".join(_format_fact(f) for f in included_facts)

        sliced_tokens = _estimate_tokens(context_text)
        full_tokens = self._full_tokens
        if full_tokens > 0:
            reduction_pct = round(max(0.0, (1.0 - sliced_tokens / full_tokens) * 100.0), 2)
        else:
            reduction_pct = 0.0

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        claim_id = claims[0].claim_id if len(claims) == 1 else f"batch:{len(claims)}"

        return SlicedContext(
            claim_id=claim_id,
            included_fact_ids=included_ids,
            context_text=context_text,
            full_token_estimate=full_tokens,
            sliced_token_estimate=sliced_tokens,
            token_reduction_pct=reduction_pct,
            slice_latency_ms=latency_ms,
        )
