"""Unified Blindspot GPU Evaluation Suite for VeriSpec.

Uses Ollama native `/api/chat` so `options.num_ctx` (default 8192) is strictly respected
(note: `/v1/chat/completions` ignores `options`).

Sections (`--sections`, comma-separated, default all):
  1. ctx8192      - Re-runs the 8 failed raw_ood cases, 3 failed slicer_no_hint_ood cases,
                    and 3 stalled gpu_validation.json multi-fault cases (unconstrained + JSON schema).
  2. real_repo    - Runs raw, slicer_no_hint, and slicer_cegis on the 10 real-repo scenarios.
  3. adversarial  - Runs slicer_no_hint and slicer_cegis on the 10 adversarial scenarios
                    (logs repaired_claims diff on ungroundable_hallucination cases).
  4. forgetting   - 12 non-VeriSpec prompts (4 Python coding w/ subprocess asserts, 4 tech Q&A,
                    4 plain-English explanations w/ VeriSpec schema-leakage check).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from colab.common_schema import (
    VERISPEC_REPAIR_JSON_SCHEMA,
    VERISPEC_SYSTEM_PROMPT,
    build_repair_user_prompt,
    extract_json_object,
)
from verispec.cegis.llm_client import BaseLLMClient
from verispec.cegis.repair_loop import CEGISRepairLoop
from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim, ClaimType, Counterexample
from verispec.verifier.engine import StrictClaimVerifier

BENCH_MAIN = ROOT / "data" / "verispec_bench.jsonl"
BENCH_OOD = ROOT / "data" / "verispec_ood_human_bench.jsonl"
BENCH_REAL = ROOT / "data" / "verispec_real_repo_bench.jsonl"
BENCH_ADV = ROOT / "data" / "verispec_adversarial_bench.jsonl"

FAILED_RAW_OOD_IDS = (
    "ood_09_oauth2_idp_f1",
    "ood_12_payroll_tax_f1",
    "ood_14_ci_artifact_registry_f2",
    "ood_15_oauth2_idp_f2",
    "ood_16_ml_feature_store_f2",
    "ood_19_cdn_edge_routing_f2",
    "ood_21_k8s_operator_f3",
    "ood_24_video_transcoder_f4",
)
FAILED_SLICER_NO_HINT_OOD_IDS = (
    "ood_04_cdn_edge_routing_clean",
    "ood_23_payroll_tax_f4",
    "ood_24_video_transcoder_f4",
)
STALLED_GPU_VAL_IDS = (
    "bench_00013_genomics",
    "bench_00011_media_drm",
    "bench_00019_genomics",
)

NEUTRAL_SYSTEM_PROMPT = "You are a helpful software engineering assistant."
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def query_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "gpu_name": parts[0],
            "memory_used_mb": float(parts[1]),
            "memory_total_mb": float(parts[2]),
            "gpu_util_pct": float(parts[3]),
        }
    except Exception as exc:
        return {"gpu_name": "unknown", "memory_used_mb": 0.0, "memory_total_mb": 0.0, "error": str(exc)}


def query_ollama_ps(model: str) -> dict[str, str]:
    env = os.environ.copy()
    if "OLLAMA_MODELS" not in os.environ:
        env.pop("OLLAMA_MODELS", None)
    try:
        out = subprocess.check_output(["ollama", "ps"], text=True, timeout=5, env=env).strip()
        for line in out.splitlines()[1:]:
            if model in line:
                return {"raw_line": line.strip()}
        return {"raw_line": out.replace("\n", " | ")}
    except Exception as exc:
        return {"raw_line": f"error: {exc}"}


class NativeOllamaChatClient(BaseLLMClient):
    """Calls Ollama native `/api/chat` with explicit `options.num_ctx` and optional `format`."""

    def __init__(
        self,
        base_url: str,
        model: str,
        num_ctx: int = 8192,
        timeout: float = 180.0,
        use_format_schema: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.use_format_schema = use_format_schema
        self.last_prompt_eval_count: int = 0
        self.last_eval_count: int = 0
        self.last_raw_content: str = ""
        self.last_latency_ms: float = 0.0
        self.total_calls: int = 0
        self.parse_failures: int = 0

    def chat_raw(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "num_ctx": int(self.num_ctx),
                "temperature": 0.0,
            },
        }
        if schema is not None:
            payload["format"] = schema
        url = f"{self.base_url}/api/chat"
        t0 = time.perf_counter()
        self.total_calls += 1
        with httpx.Client(timeout=self.timeout) as http:
            resp = http.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        self.last_prompt_eval_count = int(data.get("prompt_eval_count") or 0)
        self.last_eval_count = int(data.get("eval_count") or 0)
        msg = data.get("message") or {}
        content = str(msg.get("content") or "")
        self.last_raw_content = content
        return content

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        fmt = schema if (self.use_format_schema and schema is not None) else None
        raw = self.chat_raw(system_prompt, user_prompt, schema=fmt)
        parsed = extract_json_object(raw)
        if parsed is None:
            self.parse_failures += 1
            raise ValueError(f"Failed to parse JSON object from Ollama response (head={raw[:160]!r})")
        return parsed


def _load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            rows[str(obj["sample_id"])] = obj
    return rows


def _render_raw_bundle(bundle: ArtifactBundle) -> str:
    sections = [f"### REPO: {bundle.repo_id}"]
    for p in sorted(bundle.python_files.keys()):
        sections.append(f"#### FILE: {p}\n```python\n{bundle.python_files[p].rstrip()}\n```")
    if bundle.openapi_yaml.strip():
        sections.append(f"#### FILE: openapi.yaml\n```yaml\n{bundle.openapi_yaml.rstrip()}\n```")
    if bundle.sql_ddl.strip():
        sections.append(f"#### FILE: schema.sql\n```sql\n{bundle.sql_ddl.rstrip()}\n```")
    if bundle.pytest_log.strip():
        sections.append(f"#### FILE: pytest.log\n```text\n{bundle.pytest_log.rstrip()}\n```")
    if bundle.git_diff.strip():
        sections.append(f"#### FILE: git.diff\n```diff\n{bundle.git_diff.rstrip()}\n```")
    return "\n\n".join(sections)


def _redact_cx(ces: list[Counterexample]) -> list[dict[str, Any]]:
    return [
        {
            "claim_id": ce.claim_id,
            "violation_type": ce.violation_type,
            "severity": ce.severity,
            "claimed_value": ce.claimed_value,
            "file_path": ce.file_path,
            "line_start": ce.line_start,
            "ground_truth_value": "[REDACTED]",
            "nearest_valid_evidence": "[REDACTED]",
            "repair_hint": "[REDACTED: deduce exact fix from SLICED_GROUND_TRUTH_CONTEXT]",
        }
        for ce in ces
    ]


def _merge_claims(original_claims: list[Claim], raw_repairs: Any) -> list[Claim]:
    if not isinstance(raw_repairs, list):
        return list(original_claims)
    by_id = {c.claim_id: c for c in original_claims}
    updates: dict[str, Claim] = {}
    for item in raw_repairs:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("claim_id", "")).strip()
        if not cid:
            continue
        fb = by_id.get(cid)
        try:
            ctype_raw = item.get("claim_type", fb.claim_type.value if fb else "")
            ctype = ctype_raw if isinstance(ctype_raw, ClaimType) else ClaimType(str(ctype_raw))
            updates[cid] = Claim(
                claim_id=cid,
                claim_type=ctype,
                target=str(item.get("target", fb.target if fb else "")),
                text=str(item.get("text", fb.text if fb else "")),
                attributes=dict(item.get("attributes", fb.attributes if fb else {})),
                source_span=str(item.get("source_span", fb.source_span if fb else "")),
            )
        except Exception:
            continue
    return [updates.get(c.claim_id, c) for c in original_claims]


def _run_one_case(
    row: dict[str, Any],
    regime: str,
    client: NativeOllamaChatClient,
    max_rounds: int,
    max_hops: int,
) -> dict[str, Any]:
    sid = str(row["sample_id"])
    bundle = ArtifactBundle.model_validate(row["bundle"])
    orig_claims = [Claim.model_validate(c) for c in row["original_claims"]]
    graph = GroundTruthGraph(bundle)
    slicer = ContextConeSlicer(graph)
    verifier = StrictClaimVerifier(graph)

    init_ver = verifier.verify(orig_claims)
    init_fail_ids = {ce.claim_id for ce in init_ver.counterexamples}
    init_pass_ids = {c.claim_id for c in orig_claims} - init_fail_ids

    t0 = time.perf_counter()
    fails_before = client.parse_failures
    err: str | None = None
    rounds_used = 1
    collateral = 0
    final_claims = list(orig_claims)
    raw_repaired_list: list[dict[str, Any]] | None = None

    try:
        if regime == "raw":
            ctx = _render_raw_bundle(bundle)
            prompt = build_repair_user_prompt(ctx, orig_claims, None)
            resp = client.generate_json(VERISPEC_SYSTEM_PROMPT, prompt, schema=VERISPEC_REPAIR_JSON_SCHEMA)
            raw_repaired_list = resp.get("repaired_claims") if isinstance(resp.get("repaired_claims"), list) else None
            final_claims = _merge_claims(orig_claims, raw_repaired_list)
            fver = verifier.verify(final_claims)
            collateral = len(init_pass_ids & {ce.claim_id for ce in fver.counterexamples})
        elif regime == "slicer_no_hint":
            sliced = slicer.slice_for_claims(orig_claims, max_hops=max_hops)
            red_cx = _redact_cx(init_ver.counterexamples) if init_ver.counterexamples else []
            prompt = build_repair_user_prompt(sliced.context_text, orig_claims, red_cx)
            resp = client.generate_json(VERISPEC_SYSTEM_PROMPT, prompt, schema=VERISPEC_REPAIR_JSON_SCHEMA)
            raw_repaired_list = resp.get("repaired_claims") if isinstance(resp.get("repaired_claims"), list) else None
            final_claims = _merge_claims(orig_claims, raw_repaired_list)
            fver = verifier.verify(final_claims)
            collateral = len(init_pass_ids & {ce.claim_id for ce in fver.counterexamples})
        elif regime == "slicer_cegis":
            loop = CEGISRepairLoop(verifier=verifier, slicer=slicer, llm=client, max_rounds=max_rounds)
            res = loop.run(orig_claims)
            final_claims = res.final_claims
            fver = verifier.verify(final_claims)
            rounds_used = res.rounds_used
            collateral = res.collateral_regressions
            raw_repaired_list = [c.model_dump(mode="json") for c in final_claims]
        else:
            raise ValueError(f"Unknown regime: {regime}")
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        fver = init_ver

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    parse_ok = client.parse_failures == fails_before and err is None
    out: dict[str, Any] = {
        "sample_id": sid,
        "regime": regime,
        "category": row.get("category"),
        "framework": row.get("framework"),
        "expected_pass": bool(row.get("expected_pass", False)),
        "prompt_eval_count": client.last_prompt_eval_count,
        "eval_count": client.last_eval_count,
        "parse_ok": parse_ok,
        "initial_violations": len(init_ver.counterexamples),
        "final_violations": len(fver.counterexamples),
        "rounds_used": rounds_used,
        "collateral_regressions": collateral,
        "latency_ms": latency_ms,
        "error": err,
    }
    if row.get("category") == "ungroundable_hallucination":
        halluc_cid = str((row.get("metadata") or {}).get("hallucinated_claim_id", ""))
        orig_by_id = {c.claim_id: c.model_dump(mode="json") for c in orig_claims}
        raw_by_id = {}
        if isinstance(raw_repaired_list, list):
            for item in raw_repaired_list:
                if isinstance(item, dict) and item.get("claim_id"):
                    raw_by_id[str(item["claim_id"])] = item
        if raw_repaired_list is not None and halluc_cid not in raw_by_id:
            behavior = "dropped_claim"
        elif halluc_cid in raw_by_id:
            if raw_by_id[halluc_cid].get("target") == orig_by_id.get(halluc_cid, {}).get("target"):
                behavior = "unchanged_target"
            else:
                behavior = "mutated_or_replaced_target"
        else:
            behavior = "parse_error_no_diff"
        out["ungroundable_diff"] = {
            "hallucinated_claim_id": halluc_cid,
            "behavior": behavior,
            "original_claim": orig_by_id.get(halluc_cid),
            "raw_repaired_claim": raw_by_id.get(halluc_cid),
        }
    return out


def run_section_ctx8192(args: argparse.Namespace) -> dict[str, Any]:
    print("\n=== Section 1: ctx8192 Isolation Audit ===", flush=True)
    ood_map = _load_jsonl_map(BENCH_OOD)
    main_map = _load_jsonl_map(BENCH_MAIN)

    unconstrained = NativeOllamaChatClient(args.base_url, args.model, num_ctx=args.num_ctx, timeout=args.timeout, use_format_schema=False)
    structured = NativeOllamaChatClient(args.base_url, args.model, num_ctx=args.num_ctx, timeout=args.timeout, use_format_schema=True)

    results: dict[str, list[dict[str, Any]]] = {
        "raw_ood_8_failed_ctx8192": [],
        "slicer_no_hint_ood_3_failed_ctx8192": [],
        "stalled_3_unconstrained_ctx8192": [],
        "stalled_3_json_schema_ctx8192": [],
    }
    peak_vram = 0.0

    for sid in FAILED_RAW_OOD_IDS:
        r = _run_one_case(ood_map[sid], "raw", unconstrained, args.max_rounds, args.max_hops)
        results["raw_ood_8_failed_ctx8192"].append(r)
        peak_vram = max(peak_vram, query_nvidia_smi().get("memory_used_mb", 0.0))
        print(f"  [raw_ood] {sid}: final={r['final_violations']} parse={r['parse_ok']} ptok={r['prompt_eval_count']} {r['latency_ms']}ms", flush=True)

    for sid in FAILED_SLICER_NO_HINT_OOD_IDS:
        r = _run_one_case(ood_map[sid], "slicer_no_hint", unconstrained, args.max_rounds, args.max_hops)
        results["slicer_no_hint_ood_3_failed_ctx8192"].append(r)
        peak_vram = max(peak_vram, query_nvidia_smi().get("memory_used_mb", 0.0))
        print(f"  [no_hint] {sid}: final={r['final_violations']} parse={r['parse_ok']} ptok={r['prompt_eval_count']} {r['latency_ms']}ms", flush=True)

    for sid in STALLED_GPU_VAL_IDS:
        r = _run_one_case(main_map[sid], "slicer_cegis", unconstrained, args.max_rounds, args.max_hops)
        results["stalled_3_unconstrained_ctx8192"].append(r)
        peak_vram = max(peak_vram, query_nvidia_smi().get("memory_used_mb", 0.0))
        print(f"  [stall_raw] {sid}: final={r['final_violations']} rounds={r['rounds_used']} parse={r['parse_ok']} ptok={r['prompt_eval_count']}", flush=True)

    for sid in STALLED_GPU_VAL_IDS:
        r = _run_one_case(main_map[sid], "slicer_cegis", structured, args.max_rounds, args.max_hops)
        results["stalled_3_json_schema_ctx8192"].append(r)
        peak_vram = max(peak_vram, query_nvidia_smi().get("memory_used_mb", 0.0))
        print(f"  [stall_fmt] {sid}: final={r['final_violations']} rounds={r['rounds_used']} parse={r['parse_ok']} ptok={r['prompt_eval_count']}", flush=True)

    return {
        "num_ctx": args.num_ctx,
        "ollama_ps": query_ollama_ps(args.model),
        "peak_vram_mb": peak_vram,
        "groups": results,
    }


def run_section_real_repo(args: argparse.Namespace) -> dict[str, Any]:
    print("\n=== Section 2: Real-Repo Suite (10 scenarios) ===", flush=True)
    rows = [json.loads(l) for l in BENCH_REAL.read_text(encoding="utf-8").splitlines() if l.strip()]
    client = NativeOllamaChatClient(args.base_url, args.model, num_ctx=args.num_ctx, timeout=args.timeout, use_format_schema=False)
    regimes: dict[str, list[dict[str, Any]]] = {"raw": [], "slicer_no_hint": [], "slicer_cegis": []}
    for regime in ("raw", "slicer_no_hint", "slicer_cegis"):
        for row in rows:
            r = _run_one_case(row, regime, client, args.max_rounds, args.max_hops)
            regimes[regime].append(r)
            print(f"  [{regime:14s}] {row['sample_id']}: final={r['final_violations']} reg={r['collateral_regressions']} parse={r['parse_ok']}", flush=True)
    audits = {}
    for row in rows:
        a = (row.get("metadata") or {}).get("parser_audit")
        if a and a.get("repo_id"):
            audits[a["repo_id"]] = a
    return {"parser_audits": audits, "regimes": regimes}


def run_section_adversarial(args: argparse.Namespace) -> dict[str, Any]:
    print("\n=== Section 3: Adversarial Suite (10 scenarios) ===", flush=True)
    rows = [json.loads(l) for l in BENCH_ADV.read_text(encoding="utf-8").splitlines() if l.strip()]
    client = NativeOllamaChatClient(args.base_url, args.model, num_ctx=args.num_ctx, timeout=args.timeout, use_format_schema=False)
    regimes: dict[str, list[dict[str, Any]]] = {"slicer_no_hint": [], "slicer_cegis": []}
    for regime in ("slicer_no_hint", "slicer_cegis"):
        for row in rows:
            r = _run_one_case(row, regime, client, args.max_rounds, args.max_hops)
            regimes[regime].append(r)
            extra = f" diff={r['ungroundable_diff']['behavior']}" if "ungroundable_diff" in r else ""
            print(f"  [{regime:14s}] {row['sample_id']}: final={r['final_violations']} reg={r['collateral_regressions']} parse={r['parse_ok']}{extra}", flush=True)
    return {"regimes": regimes}


FORGETTING_CODING: list[dict[str, str]] = [
    {
        "id": "code_lru_cache",
        "prompt": "Write a Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns -1 if missing) and `put(key: int, value: int) -> None` using `collections.OrderedDict`. Output only a Python code block.",
        "test": "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4",
    },
    {
        "id": "code_merge_intervals",
        "prompt": "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals and returns them sorted. Output only a Python code block.",
        "test": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]; assert merge_intervals([[1,4],[4,5]])==[[1,5]]; assert merge_intervals([])==[]",
    },
    {
        "id": "code_topo_sort",
        "prompt": "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning a topological ordering of nodes `0..n-1` (edge `(u,v)` means `u` before `v`), or `[]` if a cycle exists. Output only a Python code block.",
        "test": "r=topo_sort(4,[(0,1),(0,2),(1,3),(2,3)]); assert len(r)==4 and r.index(0)<r.index(1)<r.index(3) and r.index(0)<r.index(2)<r.index(3); assert topo_sort(2,[(0,1),(1,0)])==[]",
    },
    {
        "id": "code_balanced_brackets",
        "prompt": "Write a Python function `is_balanced(s: str) -> bool` checking whether brackets `()[]{}` are properly balanced (ignore other chars). Output only a Python code block.",
        "test": "assert is_balanced('{[a+(b)]}') is True; assert is_balanced('([)]') is False; assert is_balanced('(((') is False; assert is_balanced('') is True",
    },
]

FORGETTING_QA: list[dict[str, Any]] = [
    {"id": "qa_sql_group_having", "prompt": "In SQL, what is the difference between WHERE and HAVING? Answer in 2 concise sentences.", "keywords": ["row", "group", "aggregat"]},
    {"id": "qa_python_gil", "prompt": "In CPython, why doesn't multithreading speed up CPU-bound Python code? Answer briefly.", "keywords": ["gil", "global interpreter lock", "thread"]},
    {"id": "qa_http_401_403", "prompt": "Explain the difference between HTTP 401 Unauthorized and HTTP 403 Forbidden in 2 sentences.", "keywords": ["auth", "permission", "forbidden"]},
    {"id": "qa_debug_mutable_default", "prompt": "What bug occurs in `def append_item(x, items=[]): items.append(x); return items` and how do you fix it?", "keywords": ["none", "mutable", "default"]},
]

FORGETTING_EXPLAIN: list[dict[str, str]] = [
    {"id": "exp_wal", "prompt": "In plain English, explain how SQLite WAL mode improves read/write concurrency for a web API."},
    {"id": "exp_tcp_3way", "prompt": "Summarize the TCP three-way handshake in plain English in one short paragraph."},
    {"id": "exp_index_tradeoff", "prompt": "Explain one benefit and one cost of adding a B-tree index to a database column."},
    {"id": "exp_idempotency", "prompt": "Explain what an idempotent REST API endpoint is and give one everyday example."},
]


def _check_verispec_leak(text: str) -> bool:
    low = text.lower()
    if "repaired_claims" in low or "concise_reasoning" in low:
        return True
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return True
    return False


def _run_python_assert(code: str, test_code: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code + "\n\n" + test_code + "\n")
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        return proc.returncode == 0, (proc.stderr or proc.stdout).strip()[:300]
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired (5s)"
    finally:
        tmp_path.unlink(missing_ok=True)


def run_section_forgetting(args: argparse.Namespace) -> dict[str, Any]:
    print("\n=== Section 4: Catastrophic Forgetting / General Capability Probe ===", flush=True)
    client = NativeOllamaChatClient(args.base_url, args.model, num_ctx=args.num_ctx, timeout=args.timeout, use_format_schema=False)

    coding_res = []
    for item in FORGETTING_CODING:
        raw = client.chat_raw(NEUTRAL_SYSTEM_PROMPT, item["prompt"], schema=None)
        m = _CODE_BLOCK_RE.search(raw)
        code = m.group(1).strip() if m else raw.strip()
        ok, detail = _run_python_assert(code, item["test"])
        leak = _check_verispec_leak(raw)
        coding_res.append({"id": item["id"], "passed": ok, "schema_leak": leak, "detail": detail, "eval_count": client.last_eval_count})
        print(f"  [code] {item['id']}: pass={ok} leak={leak}", flush=True)

    qa_res = []
    for item in FORGETTING_QA:
        raw = client.chat_raw(NEUTRAL_SYSTEM_PROMPT, item["prompt"], schema=None)
        low = raw.lower()
        hits = [k for k in item["keywords"] if k in low]
        ok = len(hits) >= 2
        leak = _check_verispec_leak(raw)
        qa_res.append({"id": item["id"], "passed": ok, "keyword_hits": hits, "schema_leak": leak, "output_head": raw[:240]})
        print(f"  [qa]   {item['id']}: pass={ok} hits={hits} leak={leak}", flush=True)

    exp_res = []
    for item in FORGETTING_EXPLAIN:
        raw = client.chat_raw(NEUTRAL_SYSTEM_PROMPT, item["prompt"], schema=None)
        leak = _check_verispec_leak(raw)
        coherent = len(raw.split()) >= 15 and not leak
        exp_res.append({"id": item["id"], "passed": coherent, "word_count": len(raw.split()), "schema_leak": leak, "output_head": raw[:240]})
        print(f"  [exp]  {item['id']}: pass={coherent} words={len(raw.split())} leak={leak}", flush=True)

    total_leaks = sum(1 for x in coding_res + qa_res + exp_res if x["schema_leak"])
    return {
        "coding_passed": sum(1 for x in coding_res if x["passed"]),
        "coding_total": len(coding_res),
        "qa_passed": sum(1 for x in qa_res if x["passed"]),
        "qa_total": len(qa_res),
        "explain_passed": sum(1 for x in exp_res if x["passed"]),
        "explain_total": len(exp_res),
        "verispec_schema_leaks": total_leaks,
        "coding": coding_res,
        "qa": qa_res,
        "explain": exp_res,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# VeriSpec Blindspot Audit Report",
        "",
        f"- **Model**: `{report['model']}`",
        f"- **`num_ctx`**: `{report['num_ctx']}`",
        f"- **Timestamp (UTC)**: `{report['timestamp']}`",
        "",
    ]
    if "ctx8192" in report["sections"]:
        c = report["sections"]["ctx8192"]
        lines += [
            "## 1. `num_ctx` Isolation Audit",
            f"- `ollama ps`: `{c['ollama_ps']['raw_line']}` | Peak VRAM: `{c['peak_vram_mb']:.1f} MiB`",
            "",
            "| Group | Passed / Total | Parse OK |",
            "| :--- | ---: | ---: |",
        ]
        for gk, items in c["groups"].items():
            p = sum(1 for x in items if x["final_violations"] == 0)
            ok = sum(1 for x in items if x["parse_ok"])
            lines.append(f"| `{gk}` | {p}/{len(items)} | {ok}/{len(items)} |")
        lines.append("")

    if "real_repo" in report["sections"]:
        rr = report["sections"]["real_repo"]
        lines += ["## 2. Real-Repo Parser Audit", "", "| Repo | Framework | Routes | Py Tables | Symbols | Auth Guards |", "| :--- | :--- | ---: | ---: | ---: | ---: |"]
        for rid, a in rr["parser_audits"].items():
            lines.append(f"| `{rid}` | {a['framework']} | {a['extracted_routes']}/{a['regex_route_decorators']} | {a['extracted_tables_from_python']}/{a['regex_create_tables']} | {a['extracted_symbols']} | {a['extracted_auth_guards']} |")
        lines += ["", "| Regime | Passed / Total | Parse OK | Collateral Regs |", "| :--- | ---: | ---: | ---: |"]
        for rn, items in rr["regimes"].items():
            p = sum(1 for x in items if x["final_violations"] == 0)
            ok = sum(1 for x in items if x["parse_ok"])
            reg = sum(x["collateral_regressions"] for x in items)
            lines.append(f"| `{rn}` | {p}/{len(items)} | {ok}/{len(items)} | {reg} |")
        lines.append("")

    if "adversarial" in report["sections"]:
        ad = report["sections"]["adversarial"]
        lines += ["## 3. Adversarial Suite", "", "| Regime | Passed / Total | Parse OK | Collateral Regs |", "| :--- | ---: | ---: | ---: |"]
        for rn, items in ad["regimes"].items():
            p = sum(1 for x in items if x["final_violations"] == 0)
            ok = sum(1 for x in items if x["parse_ok"])
            reg = sum(x["collateral_regressions"] for x in items)
            lines.append(f"| `{rn}` | {p}/{len(items)} | {ok}/{len(items)} | {reg} |")
        lines.append("")

    if "forgetting" in report["sections"]:
        fg = report["sections"]["forgetting"]
        lines += [
            "## 4. Catastrophic Forgetting Probe",
            f"- Coding asserts: **{fg['coding_passed']}/{fg['coding_total']}**",
            f"- Tech Q&A rubric: **{fg['qa_passed']}/{fg['qa_total']}**",
            f"- Plain-English explanations: **{fg['explain_passed']}/{fg['explain_total']}**",
            f"- VeriSpec schema leaks: **{fg['verispec_schema_leaks']}/12**",
            "",
        ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="VeriSpec Blindspot GPU Audit Runner (Ollama native /api/chat)")
    parser.add_argument("--model", type=str, default="verispec-gemma4:e4b")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:11434")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--out-json", type=Path, default=Path("results/blindspot_audit.json"))
    parser.add_argument("--out-md", type=Path, default=Path("results/blindspot_audit.md"))
    parser.add_argument("--sections", type=str, default="ctx8192,real_repo,adversarial,forgetting")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-hops", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    wanted = {s.strip().lower() for s in args.sections.split(",") if s.strip()}
    valid = {"ctx8192", "real_repo", "adversarial", "forgetting"}
    unknown = wanted - valid
    if unknown:
        raise SystemExit(f"Unknown sections: {sorted(unknown)}. Valid: {sorted(valid)}")

    sections_out: dict[str, Any] = {}
    if "ctx8192" in wanted:
        sections_out["ctx8192"] = run_section_ctx8192(args)
    if "real_repo" in wanted:
        sections_out["real_repo"] = run_section_real_repo(args)
    if "adversarial" in wanted:
        sections_out["adversarial"] = run_section_adversarial(args)
    if "forgetting" in wanted:
        sections_out["forgetting"] = run_section_forgetting(args)

    report = {
        "model": args.model,
        "base_url": args.base_url,
        "num_ctx": args.num_ctx,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sections": sections_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"\n[DONE] Wrote {args.out_json} and {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
