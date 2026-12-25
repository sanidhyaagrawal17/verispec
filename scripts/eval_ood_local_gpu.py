"""Evaluate local Ollama model on the hand-authored OOD Human-PR Stress Test.

Compares 3 regimes across all 24 scenarios in data/verispec_ood_human_bench.jsonl:
  1. raw_ood             - Full unsliced ArtifactBundle context, no counterexamples, 1 round.
  2. slicer_no_hint_ood  - ContextConeSlicer evidence + hint-redacted counterexamples, 1 round.
  3. slicer_cegis_ood    - Full production CEGISRepairLoop (max_rounds=3, full counterexamples).

By default, runs unconstrained greedy decoding (temperature=0.0) WITHOUT
response_format JSON schema forcing so raw JSON parse rate is measured honestly.

Writes:
  - results/ood_human_eval.json
  - results/ood_human_eval_table.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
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
)
from verispec.cegis.llm_client import OpenAICompatibleClient, extract_json_object
from verispec.cegis.repair_loop import CEGISRepairLoop
from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim, ClaimType, Counterexample
from verispec.verifier.engine import StrictClaimVerifier

DEFAULT_BENCH = ROOT / "data" / "verispec_ood_human_bench.jsonl"
DEFAULT_OUT_JSON = ROOT / "results" / "ood_human_eval.json"
DEFAULT_OUT_MD = ROOT / "results" / "ood_human_eval_table.md"


class InstrumentedOllamaClient(OpenAICompatibleClient):
    """OpenAI-compatible client tracking per-call latency, parse status, and raw errors."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 120.0,
        use_json_schema: bool = False,
    ) -> None:
        super().__init__(base_url=base_url, model=model, timeout=timeout)
        self.use_json_schema = use_json_schema
        self.call_latencies_ms: list[float] = []
        self.prompt_tokens: list[int] = []
        self.completion_tokens: list[int] = []
        self.total_calls: int = 0
        self.parse_successes: int = 0
        self.parse_failures: int = 0
        self.raw_failures: list[dict[str, Any]] = []
        self.current_sample_id: str = ""

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.use_json_schema and schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "verispec_repair", "schema": schema},
            }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        self.total_calls += 1
        t0 = time.perf_counter()
        raw_content = ""
        try:
            with httpx.Client(timeout=self.timeout) as http:
                resp = http.post(self._endpoint_url(), json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            if isinstance(usage.get("prompt_tokens"), int):
                self.prompt_tokens.append(usage["prompt_tokens"])
            if isinstance(usage.get("completion_tokens"), int):
                self.completion_tokens.append(usage["completion_tokens"])
            raw_content = data["choices"][0]["message"]["content"]
            parsed = extract_json_object(raw_content)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.call_latencies_ms.append(elapsed_ms)
            self.parse_successes += 1
            return parsed
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.call_latencies_ms.append(elapsed_ms)
            self.parse_failures += 1
            self.raw_failures.append(
                {
                    "sample_id": self.current_sample_id,
                    "error": f"{type(exc).__name__}: {exc}",
                    "raw_content_head": raw_content[:500],
                }
            )
            raise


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


def query_ollama_ps(model: str) -> str:
    env = os.environ.copy()
    if "OLLAMA_MODELS" not in os.environ:
        env.pop("OLLAMA_MODELS", None)
    try:
        out = subprocess.check_output(["ollama", "ps"], text=True, timeout=5, env=env).strip()
        for line in out.splitlines()[1:]:
            if model in line:
                parts = line.split()
                if len(parts) >= 5:
                    if parts[4] in ("CPU/GPU", "GPU", "CPU"):
                        return f"{parts[3]} {parts[4]}"
                    if len(parts) >= 6 and parts[5] in ("GPU", "CPU", "CPU/GPU"):
                        return f"{parts[4]} {parts[5]}"
                    return parts[4]
        return out.replace("\n", " | ")
    except Exception as exc:
        return f"error: {exc}"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def render_raw_bundle_context(bundle: ArtifactBundle) -> str:
    """Render full unsliced ArtifactBundle context cleanly for raw_ood baseline."""
    sections: list[str] = [f"### REPO: {bundle.repo_id}"]
    for path in sorted(bundle.python_files.keys()):
        sections.append(f"#### FILE: {path}\n```python\n{bundle.python_files[path].rstrip()}\n```")
    if bundle.openapi_yaml.strip():
        sections.append(f"#### FILE: openapi.yaml\n```yaml\n{bundle.openapi_yaml.rstrip()}\n```")
    if bundle.sql_ddl.strip():
        sections.append(f"#### FILE: schema.sql\n```sql\n{bundle.sql_ddl.rstrip()}\n```")
    if bundle.pytest_log.strip():
        sections.append(f"#### FILE: pytest.log\n```text\n{bundle.pytest_log.rstrip()}\n```")
    if bundle.git_diff.strip():
        sections.append(f"#### FILE: git.diff\n```diff\n{bundle.git_diff.rstrip()}\n```")
    return "\n\n".join(sections)


def redact_counterexamples(counterexamples: list[Counterexample]) -> list[dict[str, Any]]:
    """Strip ground-truth values, nearest valid evidence, and repair hints."""
    redacted: list[dict[str, Any]] = []
    for ce in counterexamples:
        redacted.append(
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
        )
    return redacted


def _merge_repaired_claims(original_claims: list[Claim], raw_repairs: Any) -> list[Claim]:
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
        fallback = by_id.get(cid)
        try:
            ctype_raw = item.get("claim_type", fallback.claim_type.value if fallback else "")
            ctype = ctype_raw if isinstance(ctype_raw, ClaimType) else ClaimType(str(ctype_raw))
            updates[cid] = Claim(
                claim_id=cid,
                claim_type=ctype,
                target=str(item.get("target", fallback.target if fallback else "")),
                text=str(item.get("text", fallback.text if fallback else "")),
                attributes=dict(item.get("attributes", fallback.attributes if fallback else {})),
                source_span=str(item.get("source_span", fallback.source_span if fallback else "")),
            )
        except Exception:
            continue
    return [updates.get(c.claim_id, c) for c in original_claims]


def _summarize_subset(cases: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(cases)
    if n == 0:
        return {
            "count": 0,
            "passed": 0,
            "json_parse_rate": 0.0,
            "zero_violation_accuracy": 0.0,
            "collateral_regression_rate": 0.0,
            "collateral_regressions_total": 0,
            "mean_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
        }
    passed = sum(1 for c in cases if c["final_violations"] == 0)
    parse_ok = sum(1 for c in cases if c["parse_ok"])
    reg_total = sum(int(c["collateral_regressions"]) for c in cases)
    reg_cases = sum(1 for c in cases if int(c["collateral_regressions"]) > 0)
    lats = [float(c["latency_ms"]) for c in cases]
    return {
        "count": n,
        "passed": passed,
        "json_parse_rate": round(parse_ok / n, 4),
        "zero_violation_accuracy": round(passed / n, 4),
        "collateral_regression_rate": round(reg_cases / n, 4),
        "collateral_regressions_total": reg_total,
        "mean_latency_ms": round(sum(lats) / n, 2),
        "p95_latency_ms": round(percentile(lats, 95.0), 2),
    }


def _evaluate_regime(
    regime: str,
    rows: list[dict[str, Any]],
    base_url: str,
    model: str,
    timeout: float,
    max_rounds: int,
    max_hops: int,
    use_json_schema: bool,
) -> tuple[dict[str, Any], float]:
    print(f"\n[regime] Running {regime} across {len(rows)} scenarios ...", flush=True)
    client = InstrumentedOllamaClient(
        base_url=base_url,
        model=model,
        timeout=timeout,
        use_json_schema=use_json_schema,
    )
    cases: list[dict[str, Any]] = []
    claim_type_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [repaired, total]
    peak_vram_mb = 0.0

    for i, row in enumerate(rows, start=1):
        sid = str(row["sample_id"])
        domain = str(row["domain"])
        fault_count = int(row.get("fault_count", 0))
        expected_pass = bool(row.get("expected_pass", False))
        client.current_sample_id = sid

        bundle = ArtifactBundle.model_validate(row["bundle"])
        orig_claims = [Claim.model_validate(c) for c in row["original_claims"]]
        graph = GroundTruthGraph(bundle)
        slicer = ContextConeSlicer(graph)
        verifier = StrictClaimVerifier(graph)

        init_ver = verifier.verify(orig_claims)
        init_failing_ids = {ce.claim_id for ce in init_ver.counterexamples}
        init_passing_ids = {c.claim_id for c in orig_claims} - init_failing_ids
        initial_violations = len(init_ver.counterexamples)

        t0 = time.perf_counter()
        calls_before = client.total_calls
        fail_before = client.parse_failures
        err_msg: str | None = None
        rounds_used = 1
        final_claims = list(orig_claims)
        collateral = 0
        final_ver = init_ver

        try:
            if regime == "raw_ood":
                raw_ctx = render_raw_bundle_context(bundle)
                user_prompt = build_repair_user_prompt(
                    sliced_context=raw_ctx,
                    original_claims=orig_claims,
                    counterexamples=None,
                )
                resp = client.generate_json(
                    VERISPEC_SYSTEM_PROMPT,
                    user_prompt,
                    schema=VERISPEC_REPAIR_JSON_SCHEMA if use_json_schema else None,
                )
                final_claims = _merge_repaired_claims(orig_claims, resp.get("repaired_claims"))
                final_ver = verifier.verify(final_claims)
                final_failing_ids = {ce.claim_id for ce in final_ver.counterexamples}
                collateral = len(init_passing_ids & final_failing_ids)

            elif regime == "slicer_no_hint_ood":
                sliced = slicer.slice_for_claims(orig_claims, max_hops=max_hops)
                redacted_cx = redact_counterexamples(init_ver.counterexamples) if init_ver.counterexamples else []
                user_prompt = build_repair_user_prompt(
                    sliced_context=sliced.context_text,
                    original_claims=orig_claims,
                    counterexamples=redacted_cx,
                )
                resp = client.generate_json(
                    VERISPEC_SYSTEM_PROMPT,
                    user_prompt,
                    schema=VERISPEC_REPAIR_JSON_SCHEMA if use_json_schema else None,
                )
                final_claims = _merge_repaired_claims(orig_claims, resp.get("repaired_claims"))
                final_ver = verifier.verify(final_claims)
                final_failing_ids = {ce.claim_id for ce in final_ver.counterexamples}
                collateral = len(init_passing_ids & final_failing_ids)

            elif regime == "slicer_cegis_ood":
                loop = CEGISRepairLoop(verifier=verifier, slicer=slicer, llm=client, max_rounds=max_rounds)
                res = loop.run(orig_claims)
                final_claims = res.final_claims
                final_ver = verifier.verify(final_claims)
                rounds_used = res.rounds_used
                collateral = res.collateral_regressions
            else:
                raise ValueError(f"Unknown regime: {regime}")
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            final_ver = verifier.verify(orig_claims)
            collateral = 0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        calls_made = client.total_calls - calls_before
        fails_made = client.parse_failures - fail_before
        parse_ok = (calls_made == 0) or (fails_made == 0)

        final_failing_ids = {ce.claim_id for ce in final_ver.counterexamples}
        for c in orig_claims:
            if c.claim_id in init_failing_ids:
                claim_type_stats[c.claim_type.value][1] += 1
                if c.claim_id not in final_failing_ids:
                    claim_type_stats[c.claim_type.value][0] += 1

        smi_now = query_nvidia_smi()
        peak_vram_mb = max(peak_vram_mb, float(smi_now.get("memory_used_mb", 0.0)))

        status = "PASS" if len(final_ver.counterexamples) == 0 else "FAIL"
        kind_tag = "clean" if expected_pass else f"f{fault_count}"
        print(
            f"  [{i:02d}/{len(rows)}] {sid} ({domain}, {kind_tag}) -> {status} "
            f"init={initial_violations} final={len(final_ver.counterexamples)} "
            f"rounds={rounds_used} reg={collateral} parse={'OK' if parse_ok else 'ERR'} {elapsed_ms:.0f}ms"
            + (f" ERR={err_msg}" if err_msg else ""),
            flush=True,
        )

        cases.append(
            {
                "scenario_id": sid,
                "domain": domain,
                "framework": row.get("framework"),
                "expected_pass": expected_pass,
                "fault_count": fault_count,
                "initial_violations": initial_violations,
                "final_violations": len(final_ver.counterexamples),
                "rounds_used": rounds_used,
                "collateral_regressions": collateral,
                "parse_ok": parse_ok,
                "latency_ms": round(elapsed_ms, 2),
                "error": err_msg,
            }
        )

    failing_cases = [c for c in cases if not c["expected_pass"]]
    clean_cases = [c for c in cases if c["expected_pass"]]

    per_claim_type: dict[str, dict[str, Any]] = {}
    for ct in sorted(ct.value for ct in ClaimType):
        rep, tot = claim_type_stats[ct]
        per_claim_type[ct] = {
            "repaired": rep,
            "total": tot,
            "accuracy": round(rep / tot, 4) if tot else 0.0,
        }

    summary = {
        "regime": regime,
        "overall": _summarize_subset(cases),
        "failing_only": _summarize_subset(failing_cases),
        "clean_controls": _summarize_subset(clean_cases),
        "llm_calls_total": client.total_calls,
        "llm_parse_successes": client.parse_successes,
        "llm_parse_failures": client.parse_failures,
        "mean_prompt_tokens": round(sum(client.prompt_tokens) / len(client.prompt_tokens), 1) if client.prompt_tokens else None,
        "max_prompt_tokens": max(client.prompt_tokens) if client.prompt_tokens else None,
        "mean_completion_tokens": round(sum(client.completion_tokens) / len(client.completion_tokens), 1) if client.completion_tokens else None,
        "per_claim_type_repair": per_claim_type,
        "raw_parse_failures": client.raw_failures[:10],
        "cases": cases,
    }
    return summary, peak_vram_mb


def render_markdown_table(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# VeriSpec OOD Human-PR Stress Test Results",
        "",
        f"- **Model**: `{report['model']}`",
        f"- **Timestamp (UTC)**: `{report['timestamp']}`",
        f"- **Structured Output (`response_format`)**: `{report['uses_json_schema_format']}`",
        f"- **GPU**: `{report['gpu_name']}` | Peak VRAM: `{report['peak_vram_mb']:.1f} / {report['total_vram_mb']:.1f} MiB` | `ollama ps`: `{report['processor_split']}`",
        "",
        "## Regime Summary (24 OOD Scenarios: 20 Failing, 4 Clean Controls)",
        "",
        "| Regime | Split | Zero-Viol Acc | JSON Parse | Collateral Reg Rate | Reg Total | Mean Latency (ms) | p95 Latency (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for regime_name in ("raw_ood", "slicer_no_hint_ood", "slicer_cegis_ood"):
        r = report["regimes"][regime_name]
        for split_key, split_label in (
            ("overall", "All (24)"),
            ("failing_only", "Failing (20)"),
            ("clean_controls", "Clean (4)"),
        ):
            s = r[split_key]
            lines.append(
                f"| `{regime_name}` | {split_label} | "
                f"{s['zero_violation_accuracy']*100:.1f}% ({s['passed']}/{s['count']}) | "
                f"{s['json_parse_rate']*100:.1f}% | "
                f"{s['collateral_regression_rate']*100:.1f}% | "
                f"{s['collateral_regressions_total']} | "
                f"{s['mean_latency_ms']:.1f} | "
                f"{s['p95_latency_ms']:.1f} |"
            )

    lines.extend([
        "",
        "## Per-ClaimType Repair Accuracy (Across Failing Claims)",
        "",
        "| ClaimType | `raw_ood` | `slicer_no_hint_ood` | `slicer_cegis_ood` |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for ct in sorted(ct.value for ct in ClaimType):
        cells = []
        for rn in ("raw_ood", "slicer_no_hint_ood", "slicer_cegis_ood"):
            d = report["regimes"][rn]["per_claim_type_repair"][ct]
            cells.append(f"{d['accuracy']*100:.1f}% ({d['repaired']}/{d['total']})")
        lines.append(f"| `{ct}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a local Ollama model on the 24-scenario OOD Human-PR Stress Test."
    )
    parser.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--base-url", type=str, default=os.getenv("VERISPEC_LLM_BASE_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--model", type=str, default=os.getenv("VERISPEC_LLM_MODEL", "verispec-gemma4:e4b"))
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-hops", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--structured-output",
        action="store_true",
        default=False,
        help="Opt in to Ollama response_format JSON schema forcing (default: disabled for honest unconstrained test).",
    )
    args = parser.parse_args()

    if not args.bench.exists():
        raise FileNotFoundError(f"OOD benchmark not found: {args.bench}. Run scripts/build_ood_bench.py first.")

    rows = [json.loads(line) for line in args.bench.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[load] Loaded {len(rows)} OOD scenarios from {args.bench}")
    print(f"[cfg] model={args.model} base_url={args.base_url} structured_output={args.structured_output}")

    smi_init = query_nvidia_smi()
    peak_vram_mb = float(smi_init.get("memory_used_mb", 0.0))
    total_vram_mb = float(smi_init.get("memory_total_mb", 0.0))

    regimes: dict[str, Any] = {}
    for regime in ("raw_ood", "slicer_no_hint_ood", "slicer_cegis_ood"):
        summary, r_peak = _evaluate_regime(
            regime=regime,
            rows=rows,
            base_url=args.base_url,
            model=args.model,
            timeout=args.timeout,
            max_rounds=args.max_rounds,
            max_hops=args.max_hops,
            use_json_schema=args.structured_output,
        )
        regimes[regime] = summary
        peak_vram_mb = max(peak_vram_mb, r_peak)

    processor_split = query_ollama_ps(args.model)
    report: dict[str, Any] = {
        "model": args.model,
        "base_url": args.base_url,
        "bench_path": str(args.bench),
        "uses_json_schema_format": bool(args.structured_output),
        "max_rounds": args.max_rounds,
        "max_hops": args.max_hops,
        "timeout_s": args.timeout,
        "gpu_name": smi_init.get("gpu_name", "unknown"),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "total_vram_mb": round(total_vram_mb, 1),
        "processor_split": processor_split,
        "mean_raw_tokens": regimes["raw_ood"].get("mean_prompt_tokens"),
        "max_raw_tokens": regimes["raw_ood"].get("max_prompt_tokens"),
        "mean_sliced_tokens": regimes["slicer_no_hint_ood"].get("mean_prompt_tokens"),
        "max_sliced_tokens": regimes["slicer_no_hint_ood"].get("max_prompt_tokens"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "regimes": regimes,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = render_markdown_table(report)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")

    print(f"\n[DONE] Wrote {args.output_json}")
    print(f"[DONE] Wrote {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
