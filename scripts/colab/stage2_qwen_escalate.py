"""Stage 2 distillation escalation: run Qwen3.8-27B strictly on Stage 1 failures and mine DPO pairs."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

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
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[stage2] WARNING: skipping corrupted JSON line {line_no} in {path}: {exc}")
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


def _prepare_failed_row(row: dict[str, Any]) -> tuple[str, GroundTruthGraph | None]:
    original_claims = coerce_claims(row.get("original_claims") or [])
    counterexamples = list(row.get("counterexamples") or [])
    # Include Stage 1 verifier counterexamples if present to help Stage 2 fix exact errors.
    stage1_ver = row.get("stage1_verification")
    if isinstance(stage1_ver, dict) and stage1_ver.get("counterexamples"):
        counterexamples = list(stage1_ver["counterexamples"])

    gt_graph: GroundTruthGraph | None = None
    bundle_raw = row.get("bundle") or row.get("artifact_bundle")
    sliced_context = str(row.get("sliced_context", "")).strip()
    if isinstance(bundle_raw, dict):
        bundle = ArtifactBundle.model_validate(bundle_raw)
        gt_graph = GroundTruthGraph(bundle)
        if not sliced_context:
            sliced_context = ContextConeSlicer(gt_graph).slice_for_claims(original_claims, max_hops=2).context_text

    prompt = str(row.get("prompt", "")).strip()
    if not prompt:
        prompt = build_repair_user_prompt(
            sliced_context=sliced_context,
            original_claims=original_claims,
            counterexamples=counterexamples,
        )
    return prompt, gt_graph


def _verify_claims(gt_graph: GroundTruthGraph | None, repaired_claims: list[Claim]) -> VerificationResult:
    if gt_graph is None:
        raise ValueError("Missing ArtifactBundle in failed row; StrictClaimVerifier requires ground truth.")
    return StrictClaimVerifier(gt_graph).verify(repaired_claims)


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
            'limit_mm_per_prompt={"image": 0, "video": 0}',
            {**engine_kwargs, "limit_mm_per_prompt": {"image": 0, "video": 0}},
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

    try:
        llm = _init_vllm_engine(engine_kwargs, label="stage2")
    except Exception as exc:
        if spec.model_id != "cyankiwi/Qwen3.8-27B-AWQ-INT4":
            raise
        print(
            f"[stage2] Primary model {spec.model_id} failed in vLLM ({type(exc).__name__}: {exc}); "
            "trying backup RedHatAI/Qwen3.8-27B-INT4..."
        )
        _clear_cuda_cache()
        backup_kwargs: dict[str, Any] = {
            **engine_kwargs,
            "model": "RedHatAI/Qwen3.8-27B-INT4",
            "quantization": "compressed-tensors",
            "kv_cache_dtype": "auto",
        }
        llm = _init_vllm_engine(backup_kwargs, label="stage2-backup")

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
            decoded = tokenizer.decode(gen[row_idx, prompt_len:], skip_special_tokens=True)
            batch_texts.append(decoded)
            results.append(decoded)
        if on_batch is not None:
            on_batch(i, batch_texts)
    return results


def run_stage2(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    vram_gb, gpu_name = detect_gpu()
    spec = select_teacher_model("qwen", vram_gb=vram_gb, gpu_name=gpu_name)
    print(f"[stage2] GPU={gpu_name} ({vram_gb:.1f} GB) -> {spec.model_id} ({spec.gpu_tier})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage1_verified = _load_jsonl(Path(args.stage1_verified))
    stage1_failed = _load_jsonl(Path(args.stage1_failed), limit=args.limit)

    sft_path = out_dir / "sft_dataset.jsonl"
    dpo_path = out_dir / "dpo_pairs.jsonl"
    failed_path = out_dir / "stage2_failed.jsonl"

    seen_sft_ids: set[str] = set()
    seen_stage2_ids: set[str] = set()
    existing_sft_count = 0
    existing_dpo_count = 0
    existing_stage2_verified = 0
    existing_stage2_failed = 0

    if args.resume:
        for row in _load_jsonl(sft_path):
            sid = str(row.get("sample_id", ""))
            existing_sft_count += 1
            if sid:
                seen_sft_ids.add(sid)
            if row.get("source") == "stage2_qwen":
                existing_stage2_verified += 1
                if sid:
                    seen_stage2_ids.add(sid)
        for row in _load_jsonl(dpo_path):
            existing_dpo_count += 1
        for row in _load_jsonl(failed_path):
            sid = str(row.get("sample_id", ""))
            existing_stage2_failed += 1
            if sid:
                seen_stage2_ids.add(sid)
        if seen_sft_ids or seen_stage2_ids:
            print(
                f"[stage2] Resuming: {existing_sft_count} SFT row(s), "
                f"{existing_dpo_count} DPO pair(s), {len(seen_stage2_ids)} stage2-processed ID(s)."
            )
    else:
        _write_jsonl(sft_path, [])
        _write_jsonl(dpo_path, [])
        _write_jsonl(failed_path, [])

    initial_sft_rows: list[dict[str, Any]] = []
    for row in stage1_verified:
        sid = str(row.get("sample_id", ""))
        if args.resume and sid and sid in seen_sft_ids:
            continue
        if "messages" in row:
            initial_sft_rows.append(
                {
                    "sample_id": sid,
                    "source": "stage1_gemma",
                    "messages": row["messages"],
                }
            )
        elif row.get("prompt") and row.get("repaired_json"):
            chatml = normalize_trace_to_chatml(row["prompt"], row["repaired_json"])
            initial_sft_rows.append(
                {
                    "sample_id": sid,
                    "source": "stage1_gemma",
                    "messages": chatml["messages"],
                }
            )
    _append_jsonl(sft_path, initial_sft_rows)

    pending_failed = [
        r for r in stage1_failed
        if not (args.resume and str(r.get("sample_id", "")) in seen_stage2_ids)
    ]

    stage2_verified_count = existing_stage2_verified
    stage2_failed_count = existing_stage2_failed
    new_sft_count = len(initial_sft_rows)
    new_dpo_count = 0
    backend_used = "skipped_no_failures"

    if pending_failed:
        prepared = [_prepare_failed_row(r) for r in pending_failed]
        prompts = [p[0] for p in prepared]

        def _process_batch(start_idx: int, batch_outputs: list[str]) -> None:
            nonlocal stage2_verified_count, stage2_failed_count, new_sft_count, new_dpo_count
            batch_sft: list[dict[str, Any]] = []
            batch_dpo: list[dict[str, Any]] = []
            batch_failed: list[dict[str, Any]] = []
            for offset, raw_out in enumerate(batch_outputs):
                pos = start_idx + offset
                row = pending_failed[pos]
                prompt, gt_graph = prepared[pos]
                sample_id = str(row.get("sample_id", ""))
                payload, repaired_claims, repaired_text, reasoning = parse_repaired_payload(raw_out)
                ver_result: VerificationResult | None = None
                if payload is not None and repaired_claims:
                    try:
                        ver_result = _verify_claims(gt_graph, repaired_claims)
                    except Exception:
                        ver_result = None

                if ver_result is not None and ver_result.passed and ver_result.failed_claims == 0:
                    stage2_verified_count += 1
                    repaired_json = {
                        "concise_reasoning": reasoning,
                        "repaired_claims": [c.model_dump(mode="json") for c in repaired_claims],
                        "repaired_text": repaired_text,
                    }
                    chatml = normalize_trace_to_chatml(
                        prompt=prompt,
                        repaired_json=repaired_json,
                        concise_reasoning=reasoning,
                    )
                    batch_sft.append(
                        {
                            "sample_id": sample_id,
                            "source": "stage2_qwen",
                            "messages": chatml["messages"],
                        }
                    )
                    chosen_text = chatml["messages"][-1]["content"]
                    rejected_text = str(row.get("stage1_raw_output", "")).strip()
                    if rejected_text and rejected_text != chosen_text:
                        batch_dpo.append(
                            {
                                "sample_id": sample_id,
                                "prompt": prompt,
                                "chosen": chosen_text,
                                "rejected": rejected_text,
                                "messages_chosen": chatml["messages"],
                                "messages_rejected": [
                                    {"role": "system", "content": VERISPEC_SYSTEM_PROMPT},
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": rejected_text},
                                ],
                            }
                        )
                else:
                    stage2_failed_count += 1
                    batch_failed.append({"sample_id": sample_id, "source": "stage2_qwen_failed"})

            _append_jsonl(sft_path, batch_sft)
            _append_jsonl(dpo_path, batch_dpo)
            _append_jsonl(failed_path, batch_failed)
            new_sft_count += len(batch_sft)
            new_dpo_count += len(batch_dpo)
            done = start_idx + len(batch_outputs)
            print(
                f"[stage2] Flushed progress {done}/{len(pending_failed)} "
                f"(+{len(batch_sft)} sft, +{len(batch_dpo)} dpo, +{len(batch_failed)} failed)"
            )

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
                print(f"[stage2] vLLM unavailable ({type(exc).__name__}: {exc}); falling back to transformers.")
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
    elif args.resume and seen_stage2_ids:
        backend_used = "resumed_complete"

    elapsed_s = round(time.perf_counter() - t0, 2)
    stats = {
        "stage": "stage2_qwen_escalate",
        "model_id": spec.model_id,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "gpu_tier": spec.gpu_tier,
        "backend": backend_used,
        "stage1_verified_in": len(stage1_verified),
        "stage1_failed_in": len(stage1_failed),
        "stage2_verified": stage2_verified_count,
        "stage2_failed": stage2_failed_count,
        "stage2_rescue_rate": round(stage2_verified_count / max(1, len(stage1_failed)), 4),
        "sft_total": existing_sft_count + new_sft_count,
        "dpo_pairs_total": existing_dpo_count + new_dpo_count,
        "elapsed_sec": elapsed_s,
    }
    (out_dir / "stage2_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[stage2] Done: {json.dumps(stats)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 2 Qwen3.8-27B escalation + DPO mining.")
    parser.add_argument("--stage1-failed", default="artifacts/stage1/stage1_failed.jsonl")
    parser.add_argument("--stage1-verified", default="artifacts/stage1/stage1_verified.jsonl")
    parser.add_argument("--out-dir", default="artifacts/stage2")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    parser.add_argument("--resume", action="store_true", help="Skip already-processed sample_ids and append incrementally.")
    return parser


def main() -> None:
    run_stage2(build_parser().parse_args())


if __name__ == "__main__":
    main()
