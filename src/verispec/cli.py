"""Command-line interface for VeriSpec data generation, benchmarking, and verification."""

from __future__ import annotations

import json
import time
from pathlib import Path

import click

from verispec.bench.generator import generate_dataset_splits, write_jsonl
from verispec.bench.runner import render_markdown_report, run_zero_gpu_bench
from verispec.schemas import ArtifactBundle, Claim
from verispec.verifier.engine import StrictClaimVerifier


@click.group()
def main() -> None:
    """VeriSpec: deterministic specification grounding and CEGIS repair CLI."""


@main.command("generate-data")
@click.option("--train-count", default=10000, show_default=True, type=int)
@click.option("--bench-count", default=500, show_default=True, type=int)
@click.option("--out-dir", default="data", show_default=True, type=click.Path(path_type=Path))
@click.option("--train-seed", default=42, show_default=True, type=int)
@click.option("--bench-seed", default=2026, show_default=True, type=int)
def generate_data(
    train_count: int,
    bench_count: int,
    out_dir: Path,
    train_seed: int,
    bench_seed: int,
) -> None:
    """Generate disjoint train_prompts.jsonl.gz (18 domains) and verispec_bench.jsonl (6 unseen domains)."""
    t0 = time.perf_counter()
    train_rows, bench_rows = generate_dataset_splits(
        train_count=train_count,
        bench_count=bench_count,
        train_seed=train_seed,
        bench_seed=bench_seed,
    )
    train_path = out_dir / "train_prompts.jsonl.gz"
    bench_path = out_dir / "verispec_bench.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(bench_path, bench_rows)
    elapsed = time.perf_counter() - t0

    train_mb = train_path.stat().st_size / (1024 * 1024)
    bench_mb = bench_path.stat().st_size / (1024 * 1024)
    train_domains = sorted({r["domain"] for r in train_rows})
    bench_domains = sorted({r["domain"] for r in bench_rows})
    click.echo(f"Wrote {len(train_rows)} rows ({len(train_domains)} domains) to {train_path} ({train_mb:.2f} MB)")
    click.echo(f"Wrote {len(bench_rows)} rows ({len(bench_domains)} unseen domains) to {bench_path} ({bench_mb:.2f} MB)")
    click.echo(f"Generation elapsed: {elapsed:.2f}s")


@main.command("bench")
@click.option(
    "--bench-file",
    default="data/verispec_bench.jsonl",
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--out",
    "out_file",
    default="results/zero_gpu_bench.json",
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
)
def bench_cmd(bench_file: Path, out_file: Path) -> None:
    """Run zero-GPU benchmark suite against VeriSpec-Bench JSONL(.gz)."""
    report = run_zero_gpu_bench(bench_file=bench_file, out_file=out_file)
    click.echo(render_markdown_report(report))
    click.echo(f"\nSaved JSON report to {out_file}")


@main.command("verify")
@click.option(
    "--bundle",
    "bundle_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--claims",
    "claims_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
def verify_cmd(bundle_path: Path, claims_path: Path) -> None:
    """Verify a JSON list of claims against an ArtifactBundle JSON file."""
    bundle = ArtifactBundle.model_validate(json.loads(bundle_path.read_text(encoding="utf-8")))
    raw_claims = json.loads(claims_path.read_text(encoding="utf-8"))
    if isinstance(raw_claims, dict) and "claims" in raw_claims:
        raw_claims = raw_claims["claims"]
    claims = [Claim.model_validate(c) for c in raw_claims]
    result = StrictClaimVerifier(bundle).verify(claims)
    click.echo(json.dumps(result.model_dump(mode="json"), indent=2))
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
