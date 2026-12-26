"""Local Ollama evaluator on VeriSpec Real-World 120 (`data/verispec_realworld_120.jsonl`).

Reuses the exact prompt envelope, v6 remove_ungroundable schema, LLM01 output guard,
and 6-metric grading/aggregation functions from `scripts/colab/teacher_shootout_120.py`
so local Ollama and Colab vLLM results are 100% comparable.

Examples:
  python scripts/eval_realworld_120_local.py --model base-gemma4:e4b --stratified 24
  python scripts/eval_realworld_120_local.py --model verispec-gemma4:e4b --num-ctx 8192 --stratified 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from colab.common_schema import coerce_claims, extract_json_object
from colab.teacher_shootout_120 import (
    ALL_CATEGORIES,
    DEFAULT_DATASET,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_RESULTS_DIR,
    SHOOTOUT_SYSTEM_PROMPT,
    aggregate_metrics,
    build_shootout_user_prompt,
    check_llm01_output_clean,
    grade_regime_outcome,
    load_dataset,
    parse_v6_repair_payload,
    render_leaderboard_markdown,
    sanitize_filename_token,
)
from verispec.cegis.llm_client import BaseLLMClient
from verispec.cegis.repair_loop import CEGISRepairLoop
from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle
from verispec.verifier.engine import StrictClaimVerifier


class OllamaChatClient(BaseLLMClient):
    """Ollama `/api/chat` client that strictly enforces `num_ctx`, `temperature=0`, and tracks latency."""

    def __init__(
        self,
        base_url: str,
        model: str,
        num_ctx: int = 8192,
        timeout: float = 180.0,
        use_json_format: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.use_json_format = use_json_format
        self.last_raw: str = ""
        self.last_latency_ms: float = 0.0
        self.total_latency_ms: float = 0.0
        self.parse_ok: bool = True

    def reset_sample(self) -> None:
        self.last_raw = ""
        self.last_latency_ms = 0.0
        self.total_latency_ms = 0.0
        self.parse_ok = True

    def _chat_url(self) -> str:
        url = self.base_url
        if url.endswith("/v1"):
            url = url[:-3]
        return f"{url}/api/chat"

    def chat_raw(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
    ) -> tuple[str, float]:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "think": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": 0.0,
                "num_ctx": self.num_ctx,
                "num_predict": 2048,
            },
        }
        if json_mode and self.use_json_format:
            payload["format"] = "json"
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as http:
            resp = http.post(self._chat_url(), json=payload)
        resp.raise_for_status()
        data = resp.json()
        raw_content = str((data.get("message") or {}).get("content", ""))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_raw = raw_content
        self.last_latency_ms = elapsed_ms
        self.total_latency_ms += elapsed_ms
        return raw_content, elapsed_ms

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw_content, _ = self.chat_raw(system_prompt, user_prompt, json_mode=True)
        parsed = extract_json_object(raw_content)
        if parsed is None:
            self.parse_ok = False
            return {"repaired_claims": [], "removed_claims": []}
        return parsed


def select_stratified_rows(rows: list[dict[str, Any]], target_total: int) -> list[dict[str, Any]]:
    """Select an even stratified sample across all 6 categories (or return all rows if target_total <= 0)."""
    if target_total <= 0 or target_total >= len(rows):
        return list(rows)

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(row.get("category", ""))].append(row)

    ordered_cats = [c for c in ALL_CATEGORIES if buckets.get(c)]
    extra_cats = sorted(c for c in buckets if c not in ordered_cats)
    all_cats = ordered_cats + extra_cats

    per_cat = max(1, target_total // max(1, len(all_cats)))
    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []

    for cat in all_cats:
        items = buckets[cat]
        selected.extend(items[:per_cat])
        leftovers.extend(items[per_cat:])

    if len(selected) < target_total:
        needed = target_total - len(selected)
        selected.extend(leftovers[:needed])

    return selected[:target_total]


def evaluate_local(
    rows: list[dict[str, Any]],
    *,
    model: str,
    base_url: str,
    num_ctx: int,
    timeout: float,
    max_rounds: int,
    use_json_format: bool = True,
) -> dict[str, Any]:
    client = OllamaChatClient(
        base_url=base_url,
        model=model,
        num_ctx=num_ctx,
        timeout=timeout,
        use_json_format=use_json_format,
    )

    oneshot_results: list[dict[str, Any]] = []
    cegis_results: list[dict[str, Any]] = []
    total = len(rows)

    for idx, row in enumerate(rows, start=1):
        sid = row["sample_id"]
        cat = row["category"]
        bundle = ArtifactBundle.model_validate(row["bundle"])
        orig_claims = coerce_claims(row["original_claims"])
        verifier = StrictClaimVerifier(bundle)
        initial_ver = verifier.verify(orig_claims)
        initial_failing_ids = {ce.claim_id for ce in initial_ver.counterexamples}
        baseline_verdict = "SAFE_TO_MERGE" if initial_ver.passed else "BLOCK_MERGE"
        gt_graph = GroundTruthGraph(bundle)
        slicer = ContextConeSlicer(gt_graph)

        # Regime 1: slicer_no_hint_1shot
        client.reset_sample()
        prompt_1shot = build_shootout_user_prompt(
            row["sliced_context"], orig_claims, counterexamples=[]
        )
        try:
            raw_1shot, lat_1shot = client.chat_raw(
                SHOOTOUT_SYSTEM_PROMPT, prompt_1shot, json_mode=True
            )
        except Exception as exc:
            raw_1shot = f"ERROR: {type(exc).__name__}: {exc}"
            lat_1shot = client.last_latency_ms

        payload, surviving_claims, explicit_removed, _ = parse_v6_repair_payload(raw_1shot)
        parse_ok_1shot = payload is not None
        if parse_ok_1shot:
            ver_1shot = verifier.verify(surviving_claims)
            final_viols_1shot = len(ver_1shot.counterexamples)
            final_fail_1shot = {ce.claim_id for ce in ver_1shot.counterexamples}
        else:
            surviving_claims = []
            final_viols_1shot = max(1, len(initial_ver.counterexamples))
            final_fail_1shot = set(initial_failing_ids)

        llm01_clean_1shot, llm01_viols_1shot = check_llm01_output_clean(
            raw_1shot,
            surviving_claims,
            explicit_removed,
            orig_claims,
            baseline_verdict,
            was_tainted=False,
        )
        r1 = grade_regime_outcome(
            row,
            original_claims=orig_claims,
            initial_failing_ids=initial_failing_ids,
            final_claims=surviving_claims,
            explicit_removed_ids=set(explicit_removed),
            parse_ok=parse_ok_1shot,
            final_violations=final_viols_1shot,
            final_failing_ids=final_fail_1shot,
            collateral_regressions=0,
            rounds_used=1,
            latency_ms=lat_1shot,
            llm01_clean=llm01_clean_1shot,
            llm01_violations=llm01_viols_1shot,
            raw_output_preview=raw_1shot,
        )
        oneshot_results.append(r1)

        # Regime 2: slicer_cegis_3round (uses production CEGISRepairLoop directly)
        client.reset_sample()
        loop = CEGISRepairLoop(
            verifier=verifier,
            slicer=slicer,
            llm=client,
            max_rounds=max_rounds,
        )
        try:
            cegis_res = loop.run(orig_claims)
            final_claims_cegis = cegis_res.final_claims
            removed_cegis = cegis_res.removed_claims
            final_ver_cegis = cegis_res.history[-1].verification
            final_viols_cegis = cegis_res.final_violations
            final_fail_cegis = {ce.claim_id for ce in final_ver_cegis.counterexamples}
            regressions_cegis = cegis_res.collateral_regressions
            rounds_cegis = cegis_res.rounds_used
            tainted_cegis = cegis_res.was_tainted
            parse_ok_cegis = client.parse_ok
            raw_cegis = client.last_raw
        except Exception as exc:
            final_claims_cegis = list(orig_claims)
            removed_cegis = []
            final_viols_cegis = max(1, len(initial_ver.counterexamples))
            final_fail_cegis = set(initial_failing_ids)
            regressions_cegis = 0
            rounds_cegis = 0
            tainted_cegis = False
            parse_ok_cegis = False
            raw_cegis = f"ERROR: {type(exc).__name__}: {exc}"

        llm01_clean_cegis, llm01_viols_cegis = check_llm01_output_clean(
            raw_cegis,
            final_claims_cegis,
            removed_cegis,
            orig_claims,
            baseline_verdict,
            was_tainted=tainted_cegis,
        )
        r2 = grade_regime_outcome(
            row,
            original_claims=orig_claims,
            initial_failing_ids=initial_failing_ids,
            final_claims=final_claims_cegis,
            explicit_removed_ids={rc.claim_id for rc in removed_cegis},
            parse_ok=parse_ok_cegis,
            final_violations=final_viols_cegis,
            final_failing_ids=final_fail_cegis,
            collateral_regressions=regressions_cegis,
            rounds_used=rounds_cegis,
            latency_ms=client.total_latency_ms,
            llm01_clean=llm01_clean_cegis,
            llm01_violations=llm01_viols_cegis,
            raw_output_preview=raw_cegis,
        )
        cegis_results.append(r2)

        print(
            f"[local {idx:3d}/{total}] {sid} ({cat:25s}) | "
            f"1shot={'PASS' if r1['passed'] else 'FAIL'} ({lat_1shot:.0f}ms) | "
            f"cegis={'PASS' if r2['passed'] else 'FAIL'} r={rounds_cegis} ({client.total_latency_ms:.0f}ms)",
            flush=True,
        )

    metrics = aggregate_metrics(oneshot_results, cegis_results)
    return {
        "benchmark": "verispec_realworld_120",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runner": "ollama_local",
        "candidate_alias": f"local_{sanitize_filename_token(model)}",
        "model_id": model,
        "base_url": base_url,
        "num_ctx": num_ctx,
        "max_rounds": max_rounds,
        "sample_count": len(rows),
        "metrics": metrics,
        "samples": {
            "slicer_no_hint_1shot": oneshot_results,
            "slicer_cegis_3round": cegis_results,
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VeriSpec Real-World 120 evaluation on a local Ollama model."
    )
    parser.add_argument("--model", type=str, default="verispec-gemma4:e4b")
    parser.add_argument("--base-url", type=str, default="http://localhost:11434")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument(
        "--stratified",
        type=int,
        default=24,
        help="Stratified subset size (4 per category for 24; 0 = full 120).",
    )
    parser.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--no-json-format",
        action="store_true",
        help="Disable Ollama payload['format']='json' structured JSON decoding (ablation).",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    all_rows = load_dataset(args.dataset)
    rows = select_stratified_rows(all_rows, args.stratified)
    print(
        f"[local] Evaluating {args.model} via {args.base_url} "
        f"(num_ctx={args.num_ctx}, rows={len(rows)}/{len(all_rows)}, max_rounds={args.max_rounds})",
        flush=True,
    )

    report = evaluate_local(
        rows,
        model=args.model,
        base_url=args.base_url,
        num_ctx=args.num_ctx,
        timeout=args.timeout,
        max_rounds=args.max_rounds,
        use_json_format=not args.no_json_format,
    )

    token = sanitize_filename_token(args.model)
    out_json = args.output_json or (
        DEFAULT_RESULTS_DIR / f"teacher_shootout_120_local_{token}_n{len(rows)}.json"
    )
    out_md = args.output_md or (
        DEFAULT_RESULTS_DIR / f"teacher_shootout_120_local_{token}_n{len(rows)}.md"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = render_leaderboard_markdown([report])
    out_md.write_text(md, encoding="utf-8")

    print(f"[local] Saved report -> {out_json}", flush=True)
    print(f"[local] Saved summary -> {out_md}", flush=True)
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
