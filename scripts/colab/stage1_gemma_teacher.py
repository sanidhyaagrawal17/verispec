"""Stage 1 distillation: generate verified claim repairs with google/gemma-4-26B-A4B-it."""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo scripts/ and src/ are importable when invoked standalone on Colab.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common_schema import (
    VERISPEC_REPAIR_JSON_SCHEMA,
    VERISPEC_SYSTEM_PROMPT,
    TeacherModelSpec,
    build_repair_user_prompt,
    coerce_claims,
    detect_gpu,
    normalize_trace_to_chatml,
    parse_repaired_payload,
    select_teacher_model,
)
from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim, VerificationResult
from verispec.verifier.engine import StrictClaimVerifier


def _load_jsonl(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[stage1] WARNING: skipping corrupted JSON line {line_no} in {path}: {exc}")
                continue
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _prepare_row(row: dict[str, Any]) -> tuple[str, GroundTruthGraph | None, list[Claim], list[dict[str, Any]]]:
    """Prepare canonical prompt, GroundTruthGraph (if bundle present), claims, and counterexamples."""
    original_claims = coerce_claims(row.get("original_claims") or row.get("claims") or [])
    counterexamples = list(row.get("counterexamples") or [])

    gt_graph: GroundTruthGraph | None = None
    sliced_context = str(row.get("sliced_context", "")).strip()

    bundle_raw = row.get("bundle") or row.get("artifact_bundle")
    if isinstance(bundle_raw, dict):
        bundle = ArtifactBundle.model_validate(bundle_raw)
        gt_graph = GroundTruthGraph(bundle)
        if not sliced_context:
            slicer = ContextConeSlicer(gt_graph)
            sliced_context = slicer.slice_for_claims(original_claims, max_hops=2).context_text

    if not sliced_context and gt_graph is not None:
        sliced_context = gt_graph.full_context_text()

    prompt = row.get("prompt")
    if not prompt:
        prompt = build_repair_user_prompt(
            sliced_context=sliced_context,
            original_claims=original_claims,
            counterexamples=counterexamples,
        )
    return str(prompt), gt_graph, original_claims, counterexamples


def _verify_claims(
    gt_graph: GroundTruthGraph | None,
    repaired_claims: list[Claim],
) -> VerificationResult:
    if gt_graph is None:
        raise ValueError("Missing ArtifactBundle in input row; StrictClaimVerifier requires ground truth.")
    verifier = StrictClaimVerifier(gt_graph)
    return verifier.verify(repaired_claims)


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _is_arg_validation_error(exc: Exception) -> bool:
    if isinstance(exc, (TypeError, ValueError)):
        return True
    try:
        from pydantic import ValidationError

        if isinstance(exc, ValidationError):
            return True
    except Exception:
        pass
    return False


def _init_vllm_engine(engine_kwargs: dict[str, Any], label: str) -> Any:
    from vllm import LLM

    attempts: list[tuple[str, dict[str, Any]]] = [
        ("language_model_only=True", {**engine_kwargs, "language_model_only": True}),
        (
            'limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0}',
            {**engine_kwargs, "limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}},
        ),
        ("plain", dict(engine_kwargs)),
    ]
    last_exc: Exception | None = None
    for idx, (opt_name, kwargs) in enumerate(attempts):
        try:
            print(f"[{label}] Attempting vLLM init ({opt_name}) for model={kwargs.get('model')}...")
            llm = LLM(**kwargs)
            print(f"[{label}] vLLM init SUCCEEDED ({opt_name}) for model={kwargs.get('model')}.")
            return llm
        except Exception as exc:
            last_exc = exc
            print(f"[{label}] vLLM init FAILED ({opt_name}): {type(exc).__name__}: {exc}")
            _clear_cuda_cache()
            if idx < len(attempts) - 1 and _is_arg_validation_error(exc):
                print(f"[{label}] Retrying vLLM init with next option after argument validation error...")
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _generate_with_vllm(
    spec: TeacherModelSpec,
    prompts: list[str],
    max_new_tokens: int,
    temperature: float,
    chunk_size: int = 250,
    on_batch: Any = None,
) -> list[str]:
    from vllm import SamplingParams

    engine_kwargs: dict[str, Any] = {
        "model": spec.model_id,
        "dtype": spec.dtype,
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.88,
        "trust_remote_code": True,
    }
    if spec.quantization in {"compressed-tensors", "fp8"}:
        engine_kwargs["quantization"] = spec.quantization

    llm = _init_vllm_engine(engine_kwargs, label="stage1")
    tokenizer = llm.get_tokenizer()

    formatted_prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": VERISPEC_SYSTEM_PROMPT},
                {"role": "user", "content": p},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]

    sampling_kwargs: dict[str, Any] = {
        "temperature": temperature,
        "max_tokens": max_new_tokens,
        "top_p": 0.95,
    }

    # Prefer structured JSON decoding if supported by installed vLLM version.
    try:
        from vllm.sampling_params import GuidedDecodingParams

        sampling_kwargs["guided_decoding"] = GuidedDecodingParams(json=VERISPEC_REPAIR_JSON_SCHEMA)
    except Exception:
        try:
            from vllm.sampling_params import StructuredOutputsParams

            sampling_kwargs["structured_outputs"] = StructuredOutputsParams(json=VERISPEC_REPAIR_JSON_SCHEMA)
        except Exception:
            pass

    params = SamplingParams(**sampling_kwargs)
    results: list[str] = []
    step = max(1, chunk_size)
    for start in range(0, len(formatted_prompts), step):
        chunk = formatted_prompts[start : start + step]
        outputs = llm.generate(chunk, params)
        chunk_texts = [out.outputs[0].text if out.outputs else "" for out in outputs]
        results.extend(chunk_texts)
        if on_batch is not None:
            on_batch(start, chunk_texts)
    return results


def _generate_with_transformers(
    spec: TeacherModelSpec,
    prompts: list[str],
    max_new_tokens: int,
    temperature: float,
    batch_size: int,
    on_batch: Any = None,
) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(spec.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if spec.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16 if spec.dtype == "bfloat16" else "auto"

    model = AutoModelForCausalLM.from_pretrained(spec.model_id, **model_kwargs)
    model.eval()

    results: list[str] = []
    step = max(1, batch_size)
    for i in range(0, len(prompts), step):
        batch = prompts[i : i + step]
        texts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": VERISPEC_SYSTEM_PROMPT},
                    {"role": "user", "content": p},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in batch
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=6144).to(
            model.device
        )
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        batch_texts: list[str] = []
        for row_idx in range(gen.shape[0]):
            out_tokens = gen[row_idx, prompt_len:]
            decoded = tokenizer.decode(out_tokens, skip_special_tokens=True)
            batch_texts.append(decoded)
            results.append(decoded)
        if on_batch is not None:
            on_batch(i, batch_texts)
    return results


def run_stage1(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    vram_gb, gpu_name = detect_gpu()
    spec = select_teacher_model("gemma", vram_gb=vram_gb, gpu_name=gpu_name)
    print(f"[stage1] GPU={gpu_name} ({vram_gb:.1f} GB) -> {spec.model_id} ({spec.gpu_tier})")

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_jsonl(input_path, limit=args.limit)
    if not rows:
        raise ValueError(f"No rows found in {input_path}")

    verified_path = out_dir / "stage1_verified.jsonl"
    failed_path = out_dir / "stage1_failed.jsonl"
    existing_verified: list[dict[str, Any]] = []
    existing_failed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if args.resume:
        if verified_path.exists():
            existing_verified = _load_jsonl(verified_path)
            seen_ids.update(str(r.get("sample_id", "")) for r in existing_verified if r.get("sample_id"))
        if failed_path.exists():
            existing_failed = _load_jsonl(failed_path)
            seen_ids.update(str(r.get("sample_id", "")) for r in existing_failed if r.get("sample_id"))
        if seen_ids:
            print(f"[stage1] Resuming: skipping {len(seen_ids)} already-processed sample(s).")

    pending_pairs: list[tuple[int, dict[str, Any]]] = []
    for idx, row in enumerate(rows):
        sid = str(row.get("sample_id") or row.get("id") or f"sample_{idx}")
        if args.resume and sid in seen_ids:
            continue
        pending_pairs.append((idx, row))

    if not pending_pairs and args.resume:
        stats = {
            "stage": "stage1_gemma_teacher",
            "model_id": spec.model_id,
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "gpu_tier": spec.gpu_tier,
            "backend": "resumed_complete",
            "total": len(rows),
            "verified_passed": len(existing_verified),
            "failed_escalate": len(existing_failed),
            "pass_rate": round(len(existing_verified) / max(1, len(rows)), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (out_dir / "stage1_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"[stage1] All samples already processed. {json.dumps(stats)}")
        return

    pending_indices = [p[0] for p in pending_pairs]
    pending_rows = [p[1] for p in pending_pairs]
    prepared = [_prepare_row(r) for r in pending_rows]
    prompts = [p[0] for p in prepared]

    if not args.resume:
        _write_jsonl(verified_path, [])
        _write_jsonl(failed_path, [])

    parsed_count = 0
    new_verified_count = 0
    new_failed_count = 0

    def _process_batch(start_idx: int, batch_outputs: list[str]) -> None:
        nonlocal parsed_count, new_verified_count, new_failed_count
        batch_verified: list[dict[str, Any]] = []
        batch_failed: list[dict[str, Any]] = []
        for offset, raw_out in enumerate(batch_outputs):
            pos = start_idx + offset
            idx = pending_indices[pos]
            row = pending_rows[pos]
            prompt, gt_graph, orig_claims, orig_cxs = prepared[pos]
            sample_id = row.get("sample_id") or row.get("id") or f"sample_{idx}"
            payload, repaired_claims, repaired_text, reasoning = parse_repaired_payload(raw_out)
            if payload is not None and repaired_claims:
                parsed_count += 1

            ver_error = ""
            ver_result: VerificationResult | None = None
            if payload is not None and repaired_claims:
                try:
                    ver_result = _verify_claims(gt_graph, repaired_claims)
                except Exception as exc:
                    ver_error = str(exc)
            else:
                ver_error = "json_parse_or_claim_schema_failure"

            if ver_result is not None and ver_result.passed and ver_result.failed_claims == 0:
                chatml = normalize_trace_to_chatml(
                    prompt=prompt,
                    repaired_json={
                        "concise_reasoning": reasoning,
                        "repaired_claims": [c.model_dump(mode="json") for c in repaired_claims],
                        "repaired_text": repaired_text,
                    },
                    concise_reasoning=reasoning,
                )
                batch_verified.append(
                    {
                        "sample_id": sample_id,
                        "source": "stage1_gemma",
                        "model_id": spec.model_id,
                        "prompt": prompt,
                        "repaired_json": {
                            "concise_reasoning": reasoning,
                            "repaired_claims": [c.model_dump(mode="json") for c in repaired_claims],
                            "repaired_text": repaired_text,
                        },
                        "messages": chatml["messages"],
                        "verification": ver_result.model_dump(mode="json"),
                    }
                )
            else:
                batch_failed.append(
                    {
                        "sample_id": sample_id,
                        "source": "stage1_gemma_failed",
                        "model_id": spec.model_id,
                        "prompt": prompt,
                        "bundle": row.get("bundle") or row.get("artifact_bundle"),
                        "sliced_context": row.get("sliced_context", ""),
                        "original_claims": [c.model_dump(mode="json") for c in orig_claims],
                        "counterexamples": orig_cxs,
                        "stage1_raw_output": raw_out,
                        "stage1_parsed_json": payload,
                        "stage1_error": ver_error,
                        "stage1_verification": ver_result.model_dump(mode="json") if ver_result else None,
                    }
                )

        _append_jsonl(verified_path, batch_verified)
        _append_jsonl(failed_path, batch_failed)
        new_verified_count += len(batch_verified)
        new_failed_count += len(batch_failed)
        done = start_idx + len(batch_outputs)
        print(
            f"[stage1] Flushed progress {done}/{len(pending_rows)} "
            f"(+{len(batch_verified)} verified, +{len(batch_failed)} failed)"
        )

    backend_used = args.backend
    if args.backend in {"auto", "vllm"}:
        try:
            _generate_with_vllm(
                spec=spec,
                prompts=prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                on_batch=_process_batch,
            )
            backend_used = "vllm"
        except Exception as exc:
            _clear_cuda_cache()
            if args.backend == "vllm":
                raise
            print(f"[stage1] vLLM unavailable ({type(exc).__name__}: {exc}); falling back to transformers.")
            _generate_with_transformers(
                spec=spec,
                prompts=prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                batch_size=args.batch_size,
                on_batch=_process_batch,
            )
            backend_used = "transformers"
    else:
        _generate_with_transformers(
            spec=spec,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            batch_size=args.batch_size,
            on_batch=_process_batch,
        )
        backend_used = "transformers"

    total_verified = len(existing_verified) + new_verified_count
    total_failed = len(existing_failed) + new_failed_count

    elapsed_s = round(time.perf_counter() - t0, 2)
    stats = {
        "stage": "stage1_gemma_teacher",
        "model_id": spec.model_id,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "gpu_tier": spec.gpu_tier,
        "backend": backend_used,
        "total": len(rows),
        "processed_this_run": len(pending_rows),
        "parsed": parsed_count,
        "parse_rate": round(parsed_count / max(1, len(pending_rows)), 4),
        "verified_passed": total_verified,
        "failed_escalate": total_failed,
        "pass_rate": round(total_verified / max(1, len(rows)), 4),
        "elapsed_sec": elapsed_s,
    }
    (out_dir / "stage1_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[stage1] Done: {json.dumps(stats)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 1 Gemma 4 26B-A4B teacher generation.")
    parser.add_argument("--input", default="data/train_prompts.jsonl")
    parser.add_argument("--out-dir", default="artifacts/stage1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    parser.add_argument("--resume", action="store_true", help="Skip sample_ids already in stage1_verified/failed.jsonl and append new results.")
    return parser


def main() -> None:
    run_stage1(build_parser().parse_args())


if __name__ == "__main__":
    main()
