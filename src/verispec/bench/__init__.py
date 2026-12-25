"""Procedural benchmark and distillation corpus generation and zero-GPU runner."""

from verispec.bench.generator import (
    DOMAIN_SPECS,
    generate_dataset_splits,
    generate_scenario,
    write_jsonl,
)
from verispec.bench.runner import render_markdown_report, run_zero_gpu_bench

__all__ = [
    "DOMAIN_SPECS",
    "generate_dataset_splits",
    "generate_scenario",
    "render_markdown_report",
    "run_zero_gpu_bench",
    "write_jsonl",
]
