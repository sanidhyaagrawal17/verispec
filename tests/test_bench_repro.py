"""Reproducibility, unseen-domain zero-leakage, benchmark metric, and Colab schema-parity tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from verispec.bench.generator import (
    BENCH_DOMAIN_SPECS,
    TRAIN_DOMAIN_SPECS,
    generate_dataset_splits,
    write_jsonl,
)
from verispec.bench.runner import run_zero_gpu_bench
from verispec.schemas import ClaimType

_REPO_ROOT = Path(__file__).resolve().parents[1]
_COLAB_DIR = _REPO_ROOT / "scripts" / "colab"


def _import_colab_helpers():
    if str(_COLAB_DIR) not in sys.path:
        sys.path.insert(0, str(_COLAB_DIR))
    import common_schema
    import stage1_gemma_teacher
    import stage4_eval_colab

    return common_schema, stage1_gemma_teacher, stage4_eval_colab


def test_disjoint_domains_and_repo_ids_and_diversity() -> None:
    train_rows, bench_rows = generate_dataset_splits(train_count=72, bench_count=48)
    train_ids = {r["repo_id"] for r in train_rows}
    bench_ids = {r["repo_id"] for r in bench_rows}
    assert train_ids.isdisjoint(bench_ids)

    train_domains = {r["domain"] for r in train_rows}
    bench_domains = {r["domain"] for r in bench_rows}
    assert train_domains == {d.name for d in TRAIN_DOMAIN_SPECS}
    assert bench_domains == {d.name for d in BENCH_DOMAIN_SPECS}
    assert len(train_domains) == 18
    assert len(bench_domains) == 6
    assert train_domains.isdisjoint(bench_domains)

    seen_types = {r["primary_claim_type"] for r in bench_rows}
    assert seen_types == {ct.value for ct in ClaimType}

    frameworks = {r["framework"] for r in train_rows}
    assert frameworks == {"fastapi", "flask"}

    prose_styles = {r["prose_style"] for r in train_rows}
    assert len(prose_styles) >= 4


def test_full_bench_precision_recall_fpr_and_slicer(tmp_path: Path) -> None:
    bench_file = _REPO_ROOT / "data" / "verispec_bench.jsonl"
    if not bench_file.exists():
        _, bench_rows = generate_dataset_splits(train_count=18, bench_count=500)
        bench_file = tmp_path / "verispec_bench.jsonl"
        write_jsonl(bench_file, bench_rows)

    out_file = tmp_path / "zero_gpu_bench.json"
    report = run_zero_gpu_bench(bench_file=bench_file, out_file=out_file)
    assert report["cases"] == 500
    assert len(report["domains"]) == 6
    assert report["verifier"]["precision"] == 1.0
    assert report["verifier"]["recall"] == 1.0
    assert report["verifier"]["fpr"] == 0.0
    assert report["slicer"]["mean_token_reduction_pct"] >= 70.0
    assert out_file.exists()


def test_generated_jsonl_gz_schema_parity_with_colab_scripts(tmp_path: Path) -> None:
    common_schema, stage1, stage4 = _import_colab_helpers()

    train_path = _REPO_ROOT / "data" / "train_prompts.jsonl.gz"
    bench_path = _REPO_ROOT / "data" / "verispec_bench.jsonl"
    if not train_path.exists() or not bench_path.exists():
        train_rows, bench_rows = generate_dataset_splits(train_count=18, bench_count=12)
        train_path = tmp_path / "train_prompts.jsonl.gz"
        bench_path = tmp_path / "verispec_bench.jsonl"
        write_jsonl(train_path, train_rows)
        write_jsonl(bench_path, bench_rows)

    loaded_train = stage1._load_jsonl(train_path, limit=5)
    assert len(loaded_train) == 5
    for row in loaded_train:
        prompt, gt_graph, orig_claims, cxs = stage1._prepare_row(row)
        assert isinstance(prompt, str) and "### SLICED_GROUND_TRUTH_CONTEXT" in prompt
        assert gt_graph is not None
        assert len(orig_claims) >= 1
        assert isinstance(cxs, list)

    loaded_bench = stage4._load_jsonl(bench_path, limit=5)
    assert len(loaded_bench) == 5
    for row in loaded_bench:
        claims = common_schema.coerce_claims(row["original_claims"])
        assert len(claims) >= 1
        prompt = common_schema.build_repair_user_prompt(
            sliced_context=row["sliced_context"],
            original_claims=claims,
            counterexamples=row["counterexamples"],
        )
        assert "### OUTPUT_JSON_SCHEMA" in prompt
