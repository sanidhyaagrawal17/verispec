"""Stage 3 student training: Unsloth SFT + optional DPO on google/gemma-4-E4B-it with GGUF export."""

from __future__ import annotations

try:
    import unsloth  # noqa: F401
except ImportError:
    pass

import argparse
import dataclasses
import gc
import inspect
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common_schema import detect_gpu


def _build_trainer_config(cfg_cls: Any, kwargs: dict[str, Any]) -> Any:
    """Build a Trainer config while mapping/dropping unsupported kwargs across versions."""
    accepted: set[str] = set()
    if dataclasses.is_dataclass(cfg_cls):
        accepted.update(f.name for f in dataclasses.fields(cfg_cls))
    try:
        sig = inspect.signature(cfg_cls.__init__)
        for name, param in sig.parameters.items():
            if name == "self":
                continue
            if param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                accepted.add(name)
    except (TypeError, ValueError):
        pass

    filtered = dict(kwargs)
    if "max_length" in filtered and "max_length" not in accepted and "max_seq_length" in accepted:
        filtered["max_seq_length"] = filtered.pop("max_length")

    dropped: list[str] = []
    if accepted:
        final_kwargs: dict[str, Any] = {}
        for key, value in filtered.items():
            if key in accepted:
                final_kwargs[key] = value
            else:
                dropped.append(key)
    else:
        final_kwargs = filtered

    if dropped:
        print(
            f"[stage3] Dropped unsupported {cfg_cls.__name__} kwargs: {', '.join(sorted(dropped))}",
            flush=True,
        )
    return cfg_cls(**final_kwargs)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_unsloth_model(model_id: str, max_seq_len: int, load_in_4bit: bool) -> tuple[Any, Any, Any]:
    """Load google/gemma-4-E4B-it via Unsloth FastModel (preferred) or FastLanguageModel."""
    try:
        from unsloth import FastModel as ModelLoader
    except ImportError:
        from unsloth import FastLanguageModel as ModelLoader

    model, tokenizer = ModelLoader.from_pretrained(
        model_name=model_id,
        max_seq_length=max_seq_len,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )
    model = ModelLoader.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    return ModelLoader, model, tokenizer


def _format_sft_examples(rows: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, str]]:
    formatted: list[dict[str, str]] = []
    for row in rows:
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            continue
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        formatted.append({"text": text})
    return formatted


def _export_gguf(model: Any, tokenizer: Any, gguf_dir: Path, quant_method: str) -> dict[str, Any]:
    gguf_dir.mkdir(parents=True, exist_ok=True)
    try:
        model.save_pretrained_gguf(
            str(gguf_dir),
            tokenizer,
            quantization_method=quant_method,
        )
        return {"quant": quant_method, "status": "ok", "path": str(gguf_dir)}
    except Exception as exc:
        msg = (
            f"GGUF export ({quant_method}) failed because llama.cpp converter/binary is unavailable "
            f"or errored: {exc}. To export manually on Colab, install cmake/build-essential and "
            f"clone/build https://github.com/ggml-org/llama.cpp, then run convert_hf_to_gguf.py "
            f"on the saved merged weights."
        )
        print(f"[stage3] WARNING: {msg}", flush=True)
        return {"quant": quant_method, "status": "skipped", "reason": msg}


def run_stage3(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    vram_gb, gpu_name = detect_gpu()
    use_bf16_lora = bool(args.bf16_lora and vram_gb >= 75.0)
    load_in_4bit = not use_bf16_lora

    print(
        f"[stage3] GPU={gpu_name} ({vram_gb:.1f} GB) model={args.model_id} "
        f"load_in_4bit={load_in_4bit}",
        flush=True,
    )

    import torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    sft_rows = _load_jsonl(Path(args.sft))
    if not sft_rows:
        raise ValueError(f"SFT dataset is empty or missing: {args.sft}")

    dpo_rows = _load_jsonl(Path(args.dpo)) if args.dpo else []

    out_dir = Path(args.out_dir)
    lora_dir = out_dir / "lora"
    merged_dir = out_dir / "merged"
    out_dir.mkdir(parents=True, exist_ok=True)

    _, model, raw_tokenizer = _load_unsloth_model(
        model_id=args.model_id,
        max_seq_len=args.max_seq_len,
        load_in_4bit=load_in_4bit,
    )
    text_tokenizer = getattr(raw_tokenizer, "tokenizer", raw_tokenizer)
    if getattr(text_tokenizer, "pad_token", None) is None:
        text_tokenizer.pad_token = text_tokenizer.eos_token

    sft_records = _format_sft_examples(sft_rows, raw_tokenizer)
    if not sft_records:
        raise ValueError("No valid ChatML records found in SFT dataset.")
    sft_dataset = Dataset.from_list(sft_records)

    sft_config = _build_trainer_config(
        SFTConfig,
        {
            "output_dir": str(out_dir / "sft_checkpoints"),
            "dataset_text_field": "text",
            "max_length": args.max_seq_len,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "num_train_epochs": args.epochs,
            "learning_rate": args.lr,
            "lr_scheduler_type": "cosine",
            "warmup_steps": 50,
            "optim": "adamw_8bit",
            "bf16": vram_gb >= 20.0,
            "fp16": vram_gb < 20.0,
            "logging_steps": 25,
            "save_strategy": "epoch",
            "save_total_limit": 1,
            "report_to": "none",
            "seed": 42,
        },
    )
    sft_trainer = SFTTrainer(
        model=model,
        processing_class=text_tokenizer,
        train_dataset=sft_dataset,
        args=sft_config,
    )
    sft_result = sft_trainer.train()

    lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(lora_dir))
    raw_tokenizer.save_pretrained(str(lora_dir))
    print(f"[stage3] Saved safety SFT LoRA checkpoint to {lora_dir}", flush=True)

    ran_dpo = False
    dpo_loss: float | None = None
    if len(dpo_rows) >= args.dpo_min_pairs:
        print(f"[stage3] Running DPO on {len(dpo_rows)} preference pairs...", flush=True)
        try:
            dpo_dataset = Dataset.from_list(
                [
                    {
                        "prompt": str(r["prompt"]),
                        "chosen": str(r["chosen"]),
                        "rejected": str(r["rejected"]),
                    }
                    for r in dpo_rows
                    if r.get("prompt") and r.get("chosen") and r.get("rejected")
                ]
            )
            dpo_config = _build_trainer_config(
                DPOConfig,
                {
                    "output_dir": str(out_dir / "dpo_checkpoints"),
                    "per_device_train_batch_size": 1,
                    "gradient_accumulation_steps": max(1, args.grad_accum),
                    "num_train_epochs": 1,
                    "learning_rate": args.lr * 0.1,
                    "warmup_steps": 10,
                    "optim": "adamw_8bit",
                    "beta": 0.1,
                    "max_length": args.max_seq_len,
                    "max_prompt_length": int(args.max_seq_len * 0.65),
                    "bf16": vram_gb >= 20.0,
                    "fp16": vram_gb < 20.0,
                    "logging_steps": 25,
                    "save_total_limit": 1,
                    "report_to": "none",
                    "seed": 42,
                },
            )
            dpo_trainer = DPOTrainer(
                model=model,
                ref_model=None,
                processing_class=text_tokenizer,
                train_dataset=dpo_dataset,
                args=dpo_config,
            )
            dpo_result = dpo_trainer.train()
            ran_dpo = True
            dpo_loss = float(dpo_result.training_loss)
            model.save_pretrained(str(lora_dir))
            raw_tokenizer.save_pretrained(str(lora_dir))
            print(f"[stage3] Saved SFT+DPO LoRA checkpoint to {lora_dir}", flush=True)
        except Exception as exc:
            traceback.print_exc()
            print(
                f"[stage3] WARNING: DPO failed ({exc}), keeping SFT LoRA weights",
                flush=True,
            )
            ran_dpo = False
            dpo_loss = None
    else:
        print(
            f"[stage3] Skipping DPO: found {len(dpo_rows)} pairs "
            f"(minimum required: {args.dpo_min_pairs}).",
            flush=True,
        )

    merged_dir.mkdir(parents=True, exist_ok=True)
    try:
        model.save_pretrained_merged(str(merged_dir), raw_tokenizer, save_method="merged_16bit")
    except Exception as exc:
        print(f"[stage3] WARNING: Merged 16-bit export failed: {exc}", flush=True)

    gguf_reports: list[dict[str, Any]] = []
    if args.export_gguf:
        gguf_reports.append(_export_gguf(model, raw_tokenizer, out_dir / "gguf_q4_k_m", "q4_k_m"))

    stats = {
        "stage": "stage3_train_gemma4_e4b",
        "model_id": args.model_id,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "load_in_4bit": load_in_4bit,
        "sft_examples": len(sft_records),
        "sft_loss": float(sft_result.training_loss),
        "dpo_pairs": len(dpo_rows),
        "ran_dpo": ran_dpo,
        "dpo_loss": dpo_loss,
        "lora_dir": str(lora_dir),
        "merged_dir": str(merged_dir),
        "gguf_exports": gguf_reports,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[stage3] Done: {json.dumps(stats)}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 3 Unsloth training for google/gemma-4-E4B-it.")
    parser.add_argument("--sft", default="artifacts/stage2/sft_dataset.jsonl")
    parser.add_argument("--dpo", default="artifacts/stage2/dpo_pairs.jsonl")
    parser.add_argument("--out-dir", default="artifacts/student")
    parser.add_argument("--model-id", default="google/gemma-4-E4B-it")
    parser.add_argument("--export-gguf", action="store_true")
    parser.add_argument("--bf16-lora", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--dpo-min-pairs", type=int, default=20)
    return parser


def main() -> None:
    run_stage3(build_parser().parse_args())


if __name__ == "__main__":
    main()
