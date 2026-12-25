"""Zero-GPU benchmark runner for Context-Cone slicing, StrictClaimVerifier, and offline CEGIS."""

from __future__ import annotations

import gzip
import json
import statistics
from pathlib import Path
from typing import Any

from verispec.cegis.llm_client import DeterministicRepairMockClient
from verispec.cegis.repair_loop import CEGISRepairLoop
from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim
from verispec.verifier.engine import StrictClaimVerifier


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_zero_gpu_bench(bench_file: Path, out_file: Path | None = None) -> dict[str, Any]:
    """Run deterministic zero-GPU benchmark over a VeriSpec-Bench JSONL(.gz) file."""
    rows = _load_jsonl(bench_file)
    if not rows:
        raise ValueError(f"No benchmark rows found in {bench_file}")

    token_reductions: list[float] = []
    slice_latencies: list[float] = []
    verify_latencies: list[float] = []
    full_tokens_list: list[int] = []
    sliced_tokens_list: list[int] = []

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    cegis_cases = 0
    cegis_converged = 0
    initial_violations_total = 0
    final_violations_total = 0
    collateral_regressions_total = 0

    by_claim_type: dict[str, dict[str, int]] = {}
    domains: set[str] = set()
    frameworks: dict[str, int] = {}

    for row in rows:
        domains.add(str(row.get("domain", "unknown")))
        fw = str(row.get("framework", "unknown"))
        frameworks[fw] = frameworks.get(fw, 0) + 1

        bundle = ArtifactBundle.model_validate(row["bundle"])
        claims = [Claim.model_validate(c) for c in row["original_claims"]]
        labels = {str(lbl["claim_id"]): lbl for lbl in row.get("expected_labels", [])}

        gt_graph = GroundTruthGraph(bundle)
        slicer = ContextConeSlicer(gt_graph)
        verifier = StrictClaimVerifier(gt_graph)

        sliced = slicer.slice_for_claims(claims, max_hops=2)
        token_reductions.append(sliced.token_reduction_pct)
        slice_latencies.append(sliced.slice_latency_ms)
        full_tokens_list.append(sliced.full_token_estimate)
        sliced_tokens_list.append(sliced.sliced_token_estimate)

        ver = verifier.verify(claims)
        verify_latencies.append(ver.verify_latency_ms)
        failed_ids = {cx.claim_id for cx in ver.counterexamples if cx.severity == "error"}

        for claim in claims:
            lbl = labels.get(claim.claim_id)
            if lbl is None:
                continue
            is_valid = bool(lbl["is_valid"])
            flagged = claim.claim_id in failed_ids
            bucket = by_claim_type.setdefault(claim.claim_type.value, {"tp": 0, "tn": 0, "fp": 0, "fn": 0})
            if not is_valid and flagged:
                tp += 1
                bucket["tp"] += 1
            elif is_valid and not flagged:
                tn += 1
                bucket["tn"] += 1
            elif is_valid and flagged:
                fp += 1
                bucket["fp"] += 1
            else:
                fn += 1
                bucket["fn"] += 1

        if ver.failed_claims > 0:
            cegis_cases += 1
            loop = CEGISRepairLoop(
                verifier=verifier,
                slicer=slicer,
                llm=DeterministicRepairMockClient(),
                max_rounds=3,
            )
            res = loop.run(claims)
            initial_violations_total += res.initial_violations
            final_violations_total += res.final_violations
            collateral_regressions_total += res.collateral_regressions
            if res.converged:
                cegis_converged += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    convergence_pct = (cegis_converged / cegis_cases * 100.0) if cegis_cases else 0.0

    report: dict[str, Any] = {
        "bench_file": str(bench_file),
        "cases": len(rows),
        "domains": sorted(domains),
        "frameworks": frameworks,
        "total_claims": tp + tn + fp + fn,
        "slicer": {
            "mean_full_tokens": round(statistics.mean(full_tokens_list), 2),
            "mean_sliced_tokens": round(statistics.mean(sliced_tokens_list), 2),
            "mean_token_reduction_pct": round(statistics.mean(token_reductions), 2),
            "min_token_reduction_pct": round(min(token_reductions), 2),
            "mean_slice_latency_ms": round(statistics.mean(slice_latencies), 3),
        },
        "verifier": {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr, 4),
            "mean_verify_latency_ms": round(statistics.mean(verify_latencies), 3),
            "by_claim_type": by_claim_type,
        },
        "cegis_offline": {
            "cases_with_violations": cegis_cases,
            "converged_cases": cegis_converged,
            "convergence_pct": round(convergence_pct, 2),
            "initial_violations_total": initial_violations_total,
            "final_violations_total": final_violations_total,
            "collateral_regressions_total": collateral_regressions_total,
        },
    }

    if out_file is not None:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a clean Markdown summary table for CLI output."""
    s = report["slicer"]
    v = report["verifier"]
    c = report["cegis_offline"]
    lines = [
        "# VeriSpec Zero-GPU Benchmark Summary",
        "",
        f"- **Cases:** {report['cases']} ({report['total_claims']} claims across {len(report['domains'])} unseen domains)",
        f"- **Frameworks:** {report.get('frameworks', {})}",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Context-Cone Mean Token Reduction | {s['mean_token_reduction_pct']:.2f}% |",
        f"| Context-Cone Min Token Reduction | {s['min_token_reduction_pct']:.2f}% |",
        f"| Context-Cone Mean CPU Latency | {s['mean_slice_latency_ms']:.3f} ms |",
        f"| Verifier TP / TN / FP / FN | {v['tp']} / {v['tn']} / {v['fp']} / {v['fn']} |",
        f"| Verifier Precision | {v['precision']:.4f} |",
        f"| Verifier Recall | {v['recall']:.4f} |",
        f"| Verifier F1 | {v['f1']:.4f} |",
        f"| Verifier FPR | {v['fpr']:.4f} |",
        f"| Verifier Mean CPU Latency | {v['mean_verify_latency_ms']:.3f} ms |",
        f"| CEGIS Initial Violations | {c['initial_violations_total']} |",
        f"| CEGIS Final Violations | {c['final_violations_total']} |",
        f"| CEGIS Convergence Rate | {c['convergence_pct']:.2f}% ({c['converged_cases']}/{c['cases_with_violations']}) |",
        f"| CEGIS Collateral Regressions | {c['collateral_regressions_total']} |",
    ]
    return "\n".join(lines)
