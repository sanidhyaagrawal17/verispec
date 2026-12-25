"""Stage 4 held-out VeriSpec-Bench evaluation: Base Gemma 4 E4B vs Distilled VeriSpec-Gemma4-E4B."""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common_schema import (
    VERISPEC_SYSTEM_PROMPT,
    build_repair_user_prompt,
    coerce_claims,
    detect_gpu,
    parse_repaired_payload,
)
from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim, Counterexample, VerificationResult
from verispec.verifier.engine import StrictClaimVerifier


def _load_jsonl(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def _prepare_text_tokenizer(tokenizer: Any) -> Any:
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    text_tok.padding_side = "left"
    if getattr(text_tok, "pad_token", None) is None:
        text_tok.pad_token = text_tok.eos_token
    return text_tok


def _load_auto_model(model_id: str, kwargs: dict[str, Any], load_4bit: bool) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    loaders: list[Any] = []
    try:
        from transformers import AutoModelForImageTextToText

        loaders.append(AutoModelForImageTextToText)
    except ImportError:
        pass
    loaders.append(AutoModelForCausalLM)

    last_exc: Exception | None = None
    for loader_cls in loaders:
        load_kwargs = dict(kwargs)
        if not load_4bit:
            load_kwargs["dtype"] = torch.bfloat16
        try:
            model = loader_cls.from_pretrained(model_id, **load_kwargs)
            print(f"[stage4] Loaded {model_id} via {loader_cls.__name__}", flush=True)
            return model
        except TypeError as exc:
            if not load_4bit and "dtype" in load_kwargs:
                load_kwargs.pop("dtype", None)
                load_kwargs["torch_dtype"] = torch.bfloat16
                try:
                    model = loader_cls.from_pretrained(model_id, **load_kwargs)
                    print(
                        f"[stage4] Loaded {model_id} via {loader_cls.__name__} (torch_dtype fallback)",
                        flush=True,
                    )
                    return model
                except Exception as exc2:
                    last_exc = exc2
                    continue
            last_exc = exc
        except Exception as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"Failed to load model {model_id}: {last_exc}")


def _load_hf_model(model_id: str, adapter_dir: str | None = None) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig

    vram_gb, _ = detect_gpu()
    load_4bit = vram_gb < 24.0

    if adapter_dir:
        adapter_path = Path(adapter_dir)
        if not adapter_path.exists():
            raise FileNotFoundError(f"Student adapter directory not found: {adapter_path}")
        try:
            from unsloth import FastModel

            print(
                f"[stage4] Loading student adapter via Unsloth FastModel: {adapter_path}",
                flush=True,
            )
            model, raw_tok = FastModel.from_pretrained(
                model_name=str(adapter_path),
                max_seq_length=6144,
                dtype=None,
                load_in_4bit=load_4bit,
            )
            FastModel.for_inference(model)
            return model, _prepare_text_tokenizer(raw_tok)
        except Exception as exc:
            print(
                f"[stage4] Unsloth FastModel adapter load unavailable/failed ({exc}); "
                f"falling back to Transformers + PeftModel.",
                flush=True,
            )

    raw_tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    text_tok = _prepare_text_tokenizer(raw_tokenizer)

    kwargs: dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = _load_auto_model(model_id, kwargs, load_4bit=load_4bit)
    if adapter_dir:
        adapter_path = Path(adapter_dir)
        if not adapter_path.exists():
            raise FileNotFoundError(f"Student adapter directory not found: {adapter_path}")
        model = PeftModel.from_pretrained(model, str(adapter_path))
        print(f"[stage4] Loaded adapter via PeftModel from {adapter_path}", flush=True)
        try:
            from safetensors import safe_open

            sf_path = adapter_path / "adapter_model.safetensors"
            if sf_path.exists():
                with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                    adapter_keys = list(f.keys())
                model_keys = {name for name, _ in model.named_parameters()}
                # Compare normalized lora weight prefixes against loaded model parameter names
                matched = sum(
                    1
                    for k in adapter_keys
                    if k in model_keys
                    or k.replace(".weight", ".default.weight") in model_keys
                )
                print(
                    f"[stage4] Adapter key audit: {matched}/{len(adapter_keys)} keys matched "
                    f"(missing={len(adapter_keys) - matched})",
                    flush=True,
                )
        except Exception as exc:
            print(f"[stage4] WARNING: Adapter key audit skipped ({exc})", flush=True)
    model.eval()
    return model, text_tok


def _generate_batch(
    model: Any,
    text_tok: Any,
    prompts: list[str],
    max_new_tokens: int,
) -> tuple[list[str], float]:
    import torch

    text_tok.padding_side = "left"
    texts = [
        text_tok.apply_chat_template(
            [
                {"role": "system", "content": VERISPEC_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for user_prompt in prompts
    ]
    inputs = text_tok(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=6144,
    ).to(model.device)
    input_len = inputs["input_ids"].shape[1]
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=text_tok.pad_token_id,
        )
    batch_ms = (time.perf_counter() - t0) * 1000.0
    gen_tokens = out[:, input_len:]
    decoded = text_tok.batch_decode(gen_tokens, skip_special_tokens=True)
    return decoded, batch_ms


def _generate_all_batched(
    model: Any,
    text_tok: Any,
    prompts: list[str],
    max_new_tokens: int,
    batch_size: int,
    model_label: str,
    regime: str,
    round_idx: int,
) -> tuple[list[str], list[float]]:
    import torch

    outputs: list[str] = []
    latencies_ms: list[float] = []
    total = len(prompts)
    cur_bs = max(1, batch_size)
    pos = 0
    t_start = time.perf_counter()

    while pos < total:
        chunk = prompts[pos : pos + cur_bs]
        try:
            chunk_out, batch_ms = _generate_batch(
                model,
                text_tok,
                chunk,
                max_new_tokens=max_new_tokens,
            )
            per_item_ms = batch_ms / max(1, len(chunk))
            outputs.extend(chunk_out)
            latencies_ms.extend([per_item_ms] * len(chunk))
            pos += len(chunk)
            elapsed = time.perf_counter() - t_start
            print(
                f"[stage4] {model_label} | {regime} | round {round_idx} | "
                f"{pos}/{total} ({elapsed:.1f}s)",
                flush=True,
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 1:
                next_bs = max(1, cur_bs // 2)
                print(
                    f"[stage4] WARNING: CUDA OOM at batch_size={cur_bs}; retrying with batch_size={next_bs}",
                    flush=True,
                )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cur_bs = next_bs
                continue
            raise
    return outputs, latencies_ms


def _count_collateral_regressions(
    verifier: StrictClaimVerifier,
    original_claims: list[Claim],
    repaired_claims: list[Claim],
) -> int:
    """Count claims that originally passed verification but now fail after repair."""
    orig_res = verifier.verify(original_claims)
    orig_failed_ids = {cx.claim_id for cx in orig_res.counterexamples if cx.severity == "error"}
    new_res = verifier.verify(repaired_claims)
    new_failed_ids = {cx.claim_id for cx in new_res.counterexamples if cx.severity == "error"}
    return len(new_failed_ids - orig_failed_ids)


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


def _has_merged_weights(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "config.json").exists()
        and any(path.glob("*.safetensors"))
    )


def _destroy_vllm_engine() -> None:
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
    except Exception:
        pass
    _clear_cuda_cache()


def _init_vllm_engine(
    target_model: str,
    label: str,
    enable_lora: bool = False,
) -> Any:
    from vllm import LLM

    engine_kwargs: dict[str, Any] = {
        "model": target_model,
        "dtype": "bfloat16",
        "gpu_memory_utilization": 0.88,
        "max_model_len": 8192,
        "trust_remote_code": True,
    }
    if enable_lora:
        engine_kwargs["enable_lora"] = True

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
            print(
                f"[stage4][vllm] Initializing {label} ({opt_name}) for model={target_model}",
                flush=True,
            )
            llm = LLM(**kwargs)
            print(
                f"[stage4][vllm] Engine ready for {label} ({opt_name})",
                flush=True,
            )
            return llm
        except Exception as exc:
            last_exc = exc
            print(
                f"[stage4][vllm] Init FAILED for {label} ({opt_name}): {type(exc).__name__}: {exc}",
                flush=True,
            )
            _clear_cuda_cache()
            if idx < len(attempts) - 1 and _is_arg_validation_error(exc):
                print(
                    f"[stage4][vllm] Retrying {label} with next init option...",
                    flush=True,
                )
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _generate_all_vllm(
    llm: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    model_label: str,
    regime: str,
    round_idx: int,
    lora_request: Any = None,
) -> tuple[list[str], list[float]]:
    from vllm import SamplingParams

    formatted_prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": VERISPEC_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for user_prompt in prompts
    ]
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    t0 = time.perf_counter()
    if lora_request is not None:
        raw_reqs = llm.generate(formatted_prompts, params, lora_request=lora_request)
    else:
        raw_reqs = llm.generate(formatted_prompts, params)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = elapsed_ms / max(1, len(prompts))
    outputs = [req.outputs[0].text if req.outputs else "" for req in raw_reqs]
    print(
        f"[stage4][vllm] {model_label} | {regime} | round {round_idx} | "
        f"{len(prompts)} prompts in {elapsed_ms / 1000.0:.1f}s ({per_item_ms:.1f} ms/item)",
        flush=True,
    )
    return outputs, [per_item_ms] * len(prompts)


def _eval_regime(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    regime: str,
    max_new_tokens: int,
    max_cegis_rounds: int,
    batch_size: int = 24,
    model_label: str = "model",
    backend: str = "hf",
    lora_request: Any = None,
) -> dict[str, Any]:
    states: list[dict[str, Any]] = []
    for row in rows:
        bundle_raw = row.get("bundle") or row.get("artifact_bundle")
        if not isinstance(bundle_raw, dict):
            continue
        bundle = ArtifactBundle.model_validate(bundle_raw)
        gt_graph = GroundTruthGraph(bundle)
        verifier = StrictClaimVerifier(gt_graph)
        slicer = ContextConeSlicer(gt_graph)
        original_claims = coerce_claims(row.get("original_claims") or row.get("claims") or [])

        if regime == "raw":
            context_text = gt_graph.full_context_text()
            initial_cxs: list[Counterexample] = []
        else:
            context_text = slicer.slice_for_claims(original_claims, max_hops=2).context_text
            initial_cxs = list(verifier.verify(original_claims).counterexamples)

        states.append(
            {
                "verifier": verifier,
                "original_claims": original_claims,
                "context_text": context_text,
                "current_claims": list(original_claims),
                "current_cxs": initial_cxs,
                "total_latency_ms": 0.0,
                "final_claims": [],
                "last_ver": None,
                "row_parsed": False,
                "active": True,
            }
        )

    rounds = max_cegis_rounds if regime == "slicer_cegis" else 1
    out_char_lens: list[int] = []
    unparsed_outputs = 0
    first_unparsed_sample: str | None = None
    for round_idx in range(1, rounds + 1):
        active_indices = [i for i, st in enumerate(states) if st["active"]]
        if not active_indices:
            break
        prompts = [
            build_repair_user_prompt(
                sliced_context=states[i]["context_text"],
                original_claims=states[i]["current_claims"],
                counterexamples=states[i]["current_cxs"],
            )
            for i in active_indices
        ]
        if backend == "vllm":
            raw_outputs, item_latencies = _generate_all_vllm(
                llm=model,
                tokenizer=tokenizer,
                prompts=prompts,
                max_new_tokens=max_new_tokens,
                model_label=model_label,
                regime=regime,
                round_idx=round_idx,
                lora_request=lora_request,
            )
        else:
            raw_outputs, item_latencies = _generate_all_batched(
                model=model,
                text_tok=tokenizer,
                prompts=prompts,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                model_label=model_label,
                regime=regime,
                round_idx=round_idx,
            )
        for idx, raw_out, dt_ms in zip(active_indices, raw_outputs, item_latencies):
            st = states[idx]
            st["total_latency_ms"] += dt_ms
            out_char_lens.append(len(raw_out))
            payload, repaired_claims, _, _ = parse_repaired_payload(raw_out)
            if payload is not None and repaired_claims:
                st["row_parsed"] = True
                st["final_claims"] = repaired_claims
                last_ver: VerificationResult = st["verifier"].verify(repaired_claims)
                st["last_ver"] = last_ver
                if last_ver.passed and last_ver.failed_claims == 0:
                    st["active"] = False
                else:
                    st["current_claims"] = repaired_claims
                    st["current_cxs"] = list(last_ver.counterexamples)
            else:
                unparsed_outputs += 1
                if first_unparsed_sample is None:
                    first_unparsed_sample = raw_out[:200].replace("\n", "\\n")
                st["active"] = False

    parsed = 0
    zero_viol = 0
    collateral_total = 0
    collateral_cases = 0
    latencies: list[float] = []

    for st in states:
        latencies.append(st["total_latency_ms"])
        if st["row_parsed"]:
            parsed += 1
        last_ver = st["last_ver"]
        if last_ver is not None and last_ver.passed and last_ver.failed_claims == 0:
            zero_viol += 1
        if st["final_claims"]:
            reg = _count_collateral_regressions(
                st["verifier"],
                st["original_claims"],
                st["final_claims"],
            )
            collateral_total += reg
            if reg > 0:
                collateral_cases += 1

    mean_out_chars = round(statistics.mean(out_char_lens), 1) if out_char_lens else 0.0
    sample_suffix = (
        f" | sample_unparsed={first_unparsed_sample!r}"
        if first_unparsed_sample is not None
        else ""
    )
    print(
        f"[stage4][diag] {model_label} | {regime} | mean_out_chars={mean_out_chars:.1f} "
        f"| unparsed_outputs={unparsed_outputs}/{len(out_char_lens)}{sample_suffix}",
        flush=True,
    )

    n = max(1, len(latencies))
    return {
        "regime": regime,
        "samples": len(latencies),
        "json_parse_rate": round(parsed / n, 4),
        "zero_violation_accuracy": round(zero_viol / n, 4),
        "collateral_regression_rate": round(collateral_cases / n, 4),
        "collateral_regressions_total": collateral_total,
        "mean_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": _p95(latencies),
    }


def _render_markdown_table(summary: dict[str, Any]) -> str:
    lines = [
        "# VeriSpec-Bench Colab Evaluation",
        "",
        "| Model | Regime | Samples | JSON Parse Rate | 0-Violation Acc | Collateral Reg Rate | Mean Latency (ms) | P95 Latency (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_label, regimes in summary["models"].items():
        for regime_name, m in regimes.items():
            lines.append(
                f"| {model_label} | {regime_name} | {m['samples']} "
                f"| {m['json_parse_rate'] * 100:.1f}% "
                f"| {m['zero_violation_accuracy'] * 100:.1f}% "
                f"| {m['collateral_regression_rate'] * 100:.1f}% "
                f"| {m['mean_latency_ms']:.1f} "
                f"| {m['p95_latency_ms']:.1f} |"
            )
    return "\n".join(lines) + "\n"


def _write_checkpoint(out_dir: Path, summary: dict[str, Any]) -> str:
    (out_dir / "colab_eval_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    md_table = _render_markdown_table(summary)
    (out_dir / "colab_eval_table.md").write_text(md_table, encoding="utf-8")
    return md_table


def _eval_model_regimes(
    model_label: str,
    model: Any,
    tokenizer: Any,
    bench_rows: list[dict[str, Any]],
    regimes: list[str],
    args: argparse.Namespace,
    out_dir: Path,
    summary: dict[str, Any],
    backend: str,
    lora_request: Any = None,
) -> None:
    summary["models"].setdefault(model_label, {})
    for regime in regimes:
        metrics = _eval_regime(
            model,
            tokenizer,
            bench_rows,
            regime=regime,
            max_new_tokens=args.max_new_tokens,
            max_cegis_rounds=args.max_cegis_rounds,
            batch_size=args.batch_size,
            model_label=model_label,
            backend=backend,
            lora_request=lora_request,
        )
        summary["models"][model_label][regime] = metrics
        _write_checkpoint(out_dir, summary)
        print(
            f"[stage4] Checkpoint saved: {model_label} | {regime} | "
            f"parse={metrics['json_parse_rate'] * 100:.1f}% "
            f"zero_viol={metrics['zero_violation_accuracy'] * 100:.1f}% "
            f"collat={metrics['collateral_regression_rate'] * 100:.1f}% "
            f"mean_ms={metrics['mean_latency_ms']:.1f}",
            flush=True,
        )


def _run_model_with_backend(
    model_label: str,
    target_model: str,
    bench_rows: list[dict[str, Any]],
    regimes: list[str],
    args: argparse.Namespace,
    out_dir: Path,
    summary: dict[str, Any],
    adapter_dir: str | None = None,
    use_vllm_lora: bool = False,
) -> str:
    if args.backend in ("auto", "vllm"):
        try:
            lora_request = None
            if use_vllm_lora and adapter_dir:
                from vllm.lora.request import LoRARequest

                lora_request = LoRARequest("verispec_student", 1, str(adapter_dir))
                llm = _init_vllm_engine(
                    target_model,
                    label=model_label,
                    enable_lora=True,
                )
            else:
                llm = _init_vllm_engine(
                    target_model,
                    label=model_label,
                    enable_lora=False,
                )
            try:
                tok = llm.get_tokenizer()
                _eval_model_regimes(
                    model_label=model_label,
                    model=llm,
                    tokenizer=tok,
                    bench_rows=bench_rows,
                    regimes=regimes,
                    args=args,
                    out_dir=out_dir,
                    summary=summary,
                    backend="vllm",
                    lora_request=lora_request,
                )
                return "vllm"
            finally:
                del llm
                _destroy_vllm_engine()
        except Exception as exc:
            if args.backend == "vllm":
                raise
            print(
                f"[stage4][vllm] WARNING: vLLM unavailable/failed for {model_label} "
                f"({type(exc).__name__}: {exc}); falling back to HF backend.",
                flush=True,
            )

    model, tok = _load_hf_model(target_model, adapter_dir=adapter_dir)
    try:
        _eval_model_regimes(
            model_label=model_label,
            model=model,
            tokenizer=tok,
            bench_rows=bench_rows,
            regimes=regimes,
            args=args,
            out_dir=out_dir,
            summary=summary,
            backend="hf",
        )
        return "hf"
    finally:
        del model
        _clear_cuda_cache()


def run_stage4(args: argparse.Namespace) -> None:
    bench_rows = _load_jsonl(Path(args.bench), limit=args.limit)
    if not bench_rows:
        raise ValueError(f"No benchmark rows found in {args.bench}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    regimes = ["raw", "slicer_verifier", "slicer_cegis"]
    vram_gb, gpu_name = detect_gpu()

    summary: dict[str, Any] = {
        "bench_path": str(args.bench),
        "samples": len(bench_rows),
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "base_model": args.base_model,
        "student_adapter": args.student_adapter,
        "student_merged": args.student_merged,
        "models": {},
    }

    print(
        f"[stage4] Evaluating Base model: {args.base_model} (backend={args.backend})",
        flush=True,
    )
    base_backend = _run_model_with_backend(
        model_label="Base gemma-4-E4B-it",
        target_model=args.base_model,
        bench_rows=bench_rows,
        regimes=regimes,
        args=args,
        out_dir=out_dir,
        summary=summary,
        adapter_dir=None,
        use_vllm_lora=False,
    )
    print(f"[stage4] Base evaluation finished via backend={base_backend}", flush=True)

    merged_path = Path(args.student_merged) if args.student_merged else None
    adapter_path = Path(args.student_adapter) if args.student_adapter else None
    has_merged = merged_path is not None and _has_merged_weights(merged_path)
    has_adapter = adapter_path is not None and adapter_path.exists()

    if has_merged:
        print(
            f"[stage4] Evaluating Distilled Student merged weights: {merged_path} "
            f"(backend={args.backend})",
            flush=True,
        )
        stu_backend = _run_model_with_backend(
            model_label="Distilled VeriSpec-Gemma4-E4B",
            target_model=str(merged_path),
            bench_rows=bench_rows,
            regimes=regimes,
            args=args,
            out_dir=out_dir,
            summary=summary,
            adapter_dir=None,
            use_vllm_lora=False,
        )
        print(f"[stage4] Student evaluation finished via backend={stu_backend}", flush=True)
    elif has_adapter:
        print(
            f"[stage4] Merged student weights not found at {args.student_merged}; "
            f"evaluating Distilled Student adapter: {adapter_path} (backend={args.backend})",
            flush=True,
        )
        stu_backend = _run_model_with_backend(
            model_label="Distilled VeriSpec-Gemma4-E4B",
            target_model=args.base_model,
            bench_rows=bench_rows,
            regimes=regimes,
            args=args,
            out_dir=out_dir,
            summary=summary,
            adapter_dir=str(adapter_path),
            use_vllm_lora=True,
        )
        print(f"[stage4] Student evaluation finished via backend={stu_backend}", flush=True)
    else:
        print(
            f"[stage4] Neither merged student ({args.student_merged}) nor adapter "
            f"({args.student_adapter}) found; skipping student eval.",
            flush=True,
        )

    md_table = _write_checkpoint(out_dir, summary)
    print(md_table, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 4 held-out VeriSpec-Bench Colab evaluation.")
    parser.add_argument("--bench", default="data/verispec_bench.jsonl")
    parser.add_argument("--base-model", default="google/gemma-4-E4B-it")
    parser.add_argument("--student-adapter", default="artifacts/student/lora")
    parser.add_argument("--student-merged", default="artifacts/student/merged")
    parser.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-cegis-rounds", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--batch-size", type=int, default=24)
    return parser


def main() -> None:
    run_stage4(build_parser().parse_args())


if __name__ == "__main__":
    main()
