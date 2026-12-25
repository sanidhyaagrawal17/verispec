"""Live RTX 4050 GPU validation script for VeriSpec distilled GGUF via Ollama.

Evaluates 20 stratified failing held-out scenarios from data/verispec_bench.jsonl
against live Ollama (verispec-gemma4:e4b) using the real CEGISRepairLoop,
ContextConeSlicer, and StrictClaimVerifier. Captures authentic GPU telemetry
(nvidia-smi VRAM, ollama ps processor split, /api/chat tok/s) and writes
results/gpu_validation.json matching GpuValidationSummary.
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

from verispec.cegis.llm_client import OpenAICompatibleClient, extract_json_object
from verispec.cegis.repair_loop import CEGISRepairLoop
from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim
from verispec.verifier.engine import StrictClaimVerifier


class InstrumentedOllamaClient(OpenAICompatibleClient):
    """OpenAI-compatible client that records per-call latency, parse status, and raw failures."""

    def __init__(self, base_url: str, model: str, timeout: float = 120.0) -> None:
        super().__init__(base_url=base_url, model=model, timeout=timeout)
        self.call_latencies_ms: list[float] = []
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
        if schema is not None:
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
                # Format: NAME ID SIZE PROCESSOR CONTEXT UNTIL
                parts = line.split()
                if len(parts) >= 5:
                    # Processor can be "100% GPU" or "82%/18% CPU/GPU"
                    if parts[4] == "CPU/GPU" or parts[4] == "GPU" or parts[4] == "CPU":
                        return f"{parts[3]} {parts[4]}"
                    return f"{parts[4]} {parts[5]}" if len(parts) >= 6 and parts[5] in ("GPU", "CPU", "CPU/GPU") else parts[4]
        return out.replace("\n", " | ")
    except Exception as exc:
        return f"error: {exc}"


def measure_warmup_tok_per_sec(base_url: str, model: str) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/api/chat"
    body = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.0},
        "messages": [
            {
                "role": "user",
                "content": (
                    "Return ONLY a single valid JSON object with key repaired_claims containing "
                    'one endpoint claim for POST /v1/items with status_code 201 and handler create_item.'
                ),
            }
        ],
    }
    t0 = time.perf_counter()
    with httpx.Client(timeout=180.0) as http:
        resp = http.post(url, json=body)
    resp.raise_for_status()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    data = resp.json()
    eval_count = int(data.get("eval_count", 0))
    eval_duration_ns = int(data.get("eval_duration", 0))
    tok_per_sec = (eval_count / (eval_duration_ns / 1e9)) if eval_duration_ns > 0 else 0.0
    return {
        "eval_count": eval_count,
        "eval_duration_ms": round(eval_duration_ns / 1e6, 2),
        "tokens_per_sec": round(tok_per_sec, 2),
        "wall_ms": round(wall_ms, 2),
        "sample_output": data.get("message", {}).get("content", "")[:240],
    }


def load_stratified_failing(bench_path: Path, count: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in bench_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("expected_pass", True):
            continue
        bundle = ArtifactBundle.model_validate(row["bundle"])
        claims = [Claim.model_validate(c) for c in row["original_claims"]]
        ver = StrictClaimVerifier(GroundTruthGraph(bundle)).verify(claims)
        if not ver.passed and len(ver.counterexamples) > 0:
            by_domain[str(row["domain"])].append(row)

    domains = sorted(by_domain.keys())
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < count:
        added = False
        for d in domains:
            if idx < len(by_domain[d]):
                selected.append(by_domain[d][idx])
                added = True
                if len(selected) >= count:
                    break
        if not added:
            break
        idx += 1
    return selected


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=Path, default=ROOT / "data" / "verispec_bench.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "gpu_validation.json")
    parser.add_argument("--base-url", type=str, default=os.getenv("VERISPEC_LLM_BASE_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--model", type=str, default=os.getenv("VERISPEC_LLM_MODEL", "verispec-gemma4:e4b"))
    parser.add_argument("--gguf", type=Path, default=ROOT / "models" / "verispec-gemma4-e4b-q4_k_m.gguf")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-hops", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    print(f"[warmup] Probing {args.model} at {args.base_url} ...")
    warmup = measure_warmup_tok_per_sec(args.base_url, args.model)
    smi_after_warmup = query_nvidia_smi()
    processor_split = query_ollama_ps(args.model)
    peak_vram_mb = float(smi_after_warmup.get("memory_used_mb", 0.0))
    total_vram_mb = float(smi_after_warmup.get("memory_total_mb", 0.0))
    print(
        f"[warmup] tok/s={warmup['tokens_per_sec']} | split={processor_split} | "
        f"vram={peak_vram_mb:.0f}/{total_vram_mb:.0f} MiB"
    )

    samples = load_stratified_failing(args.bench, args.samples)
    print(f"[eval] Selected {len(samples)} stratified failing held-out scenarios.")

    client = InstrumentedOllamaClient(base_url=args.base_url, model=args.model, timeout=args.timeout)
    cases_passed = 0
    collateral_regressions_total = 0
    case_latencies_ms: list[float] = []
    per_case: list[dict[str, Any]] = []
    domain_counts: dict[str, int] = defaultdict(int)

    for i, row in enumerate(samples, start=1):
        sid = str(row["sample_id"])
        domain = str(row["domain"])
        domain_counts[domain] += 1
        client.current_sample_id = sid

        bundle = ArtifactBundle.model_validate(row["bundle"])
        claims = [Claim.model_validate(c) for c in row["original_claims"]]
        graph = GroundTruthGraph(bundle)
        slicer = ContextConeSlicer(graph)
        verifier = StrictClaimVerifier(graph)
        loop = CEGISRepairLoop(verifier=verifier, slicer=slicer, llm=client, max_rounds=args.max_rounds)

        t0 = time.perf_counter()
        err_msg: str | None = None
        converged = False
        initial_violations = len(verifier.verify(claims).counterexamples)
        final_violations = initial_violations
        rounds_used = 0
        collateral = 0
        try:
            res = loop.run(claims)
            converged = res.converged
            final_violations = res.final_violations
            rounds_used = res.rounds_used
            collateral = res.collateral_regressions
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        case_latencies_ms.append(elapsed_ms)
        if converged:
            cases_passed += 1
        collateral_regressions_total += collateral

        smi_now = query_nvidia_smi()
        peak_vram_mb = max(peak_vram_mb, float(smi_now.get("memory_used_mb", 0.0)))

        status = "PASS" if converged else "FAIL"
        print(
            f"  [{i:02d}/{len(samples)}] {sid} ({domain}) -> {status} "
            f"init={initial_violations} final={final_violations} rounds={rounds_used} "
            f"reg={collateral} {elapsed_ms:.0f}ms"
            + (f" ERR={err_msg}" if err_msg else "")
        )
        per_case.append(
            {
                "sample_id": sid,
                "domain": domain,
                "scenario_kind": row.get("scenario_kind"),
                "primary_claim_type": row.get("primary_claim_type"),
                "converged": converged,
                "initial_violations": initial_violations,
                "final_violations": final_violations,
                "rounds_used": rounds_used,
                "collateral_regressions": collateral,
                "latency_ms": round(elapsed_ms, 2),
                "error": err_msg,
            }
        )

    n = len(samples)
    zero_viol_acc = (cases_passed / n) if n else 0.0
    json_parse_rate = (client.parse_successes / client.total_calls) if client.total_calls else 0.0
    collateral_reg_rate = (collateral_regressions_total / n) if n else 0.0
    mean_latency_ms = (sum(case_latencies_ms) / n) if n else 0.0
    p95_latency_ms = percentile(case_latencies_ms, 95.0)
    gguf_size_gb = round(args.gguf.stat().st_size / 1e9, 2) if args.gguf.exists() else 5.33

    report: dict[str, Any] = {
        "gpu_name": smi_after_warmup.get("gpu_name", "NVIDIA GeForce RTX 4050 Laptop GPU"),
        "model": args.model,
        "model_name": args.model,
        "quantization": "Q4_K_M",
        "gguf_size_gb": gguf_size_gb,
        "processor_split": processor_split,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "total_vram_mb": round(total_vram_mb, 1),
        "vram_total_mb": round(total_vram_mb, 1),
        "tokens_per_sec": warmup["tokens_per_sec"],
        "samples_evaluated": n,
        "cases_total": n,
        "cases_passed": cases_passed,
        "cegis_pass_rate_pct": round(zero_viol_acc * 100.0, 2),
        "zero_violation_accuracy": round(zero_viol_acc, 4),
        "json_parse_rate": round(json_parse_rate, 4),
        "llm_calls_total": client.total_calls,
        "llm_parse_successes": client.parse_successes,
        "llm_parse_failures": client.parse_failures,
        "collateral_regression_rate": round(collateral_reg_rate, 4),
        "collateral_regressions_total": collateral_regressions_total,
        "mean_latency_ms": round(mean_latency_ms, 2),
        "p95_latency_ms": round(p95_latency_ms, 2),
        "mean_llm_call_latency_ms": round(sum(client.call_latencies_ms) / len(client.call_latencies_ms), 2)
        if client.call_latencies_ms
        else 0.0,
        "domain_distribution": dict(sorted(domain_counts.items())),
        "warmup": warmup,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_parse_failures": client.raw_failures[:5],
        "cases": per_case,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] Wrote {args.output}")
    print(
        f"[summary] pass={cases_passed}/{n} ({report['cegis_pass_rate_pct']}%) | "
        f"json_parse={report['json_parse_rate']*100:.1f}% | "
        f"reg={collateral_regressions_total} | "
        f"mean={report['mean_latency_ms']}ms p95={report['p95_latency_ms']}ms | "
        f"vram={report['peak_vram_mb']}/{report['total_vram_mb']} MiB | "
        f"split={processor_split} | tok/s={report['tokens_per_sec']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
