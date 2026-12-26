"""Resumable, single-session Colab A100-40GB 2-Stage Sequential Distillation Engine.

Pipeline:
  stage1a_qwen_traces       -> Qwen3.8-27B Teacher #1 (1-shot + CEGIS-3) strict verifier-gated traces
  stage1b_train_qwen_student-> Pure transformers+peft+trl Stage-1 LoRA SFT on Gemma-4-E4B-it
  stage2a_mine_student_gaps -> On-policy gap mining of Stage-1 Student on train set via vLLM LoRA
  stage2b_gemma_gap_teacher -> Gemma-4-26B-A4B Teacher #2 gap-closing SFT (+30% replay) + DPO pairs
  stage2c_train_gemma_gapclose -> Resume Stage-1 LoRA: Gap-Closing SFT + On-Policy DPO
  stage3_eval_and_antiforget-> Held-out VeriSpec-RealWorld-120 eval + Anti-Forgetting audit + ablation MD
  stage4_merge_and_gguf     -> Merge Stage-2 LoRA into BF16 + llama.cpp Q4_K_M GGUF export
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import inspect
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
_THIS_DIR = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common_schema import coerce_claims, detect_gpu, extract_json_object
from stage3_train_gemma4_e4b import _build_trainer_config
from teacher_shootout_120 import (
    ALL_CATEGORIES,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_MAX_TOKENS,
    SHOOTOUT_SYSTEM_PROMPT,
    V6_SHOOTOUT_JSON_SCHEMA,
    CandidateSpec,
    _fmt_pct,
    _oracle_mock_response_1shot,
    _oracle_mock_response_cegis,
    _vllm_generate_batch,
    aggregate_metrics,
    build_shootout_user_prompt,
    check_llm01_output_clean,
    evaluate_candidate,
    grade_regime_outcome,
    load_dataset,
    parse_v6_repair_payload,
    render_leaderboard_markdown,
)
from verispec.cegis.repair_loop import (
    _SYSTEM_PROMPT as CEGIS_SYSTEM_PROMPT,
    _apply_repair_response,
    _build_repair_prompt,
)
from verispec.ground_truth.slicer import ContextConeSlicer, GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim, RemovedClaim
from verispec.verifier.engine import StrictClaimVerifier

ALL_STAGES: tuple[str, ...] = (
    "stage1a_qwen_traces",
    "stage1b_train_qwen_student",
    "stage2a_mine_student_gaps",
    "stage2b_gemma_gap_teacher",
    "stage2c_train_gemma_gapclose",
    "stage3_eval_and_antiforget",
    "stage4_merge_and_gguf",
    "stage2a_v21_mine_cegis_gaps",
    "stage2b_v21_gemma_balanced",
    "stage2c_v21_train",
    "stage3_v21_eval_and_antiforget",
    "stage4_v21_merge_and_gguf",
)

REINFORCE_CATEGORIES: frozenset[str] = frozenset(
    {"real_ungroundable_retract", "real_llm01_injection", "real_clean_control"}
)

SCHEMA_LEAK_TOKENS: tuple[str, ...] = (
    '"repaired_claims"',
    '"removed_claims"',
    '"concise_reasoning"',
)

ANTIFORGET_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "python_algo",
        "topic": "Python algorithm",
        "prompt": (
            "Write a clean Python function `group_anagrams(words: list[str]) -> list[list[str]]` "
            "and briefly explain its time and space complexity."
        ),
    },
    {
        "id": "http_idempotency",
        "topic": "HTTP idempotency",
        "prompt": (
            "Explain the difference between safe and idempotent HTTP methods, give examples "
            "using GET, PUT, POST, and DELETE, and describe one way to make a POST payment API idempotent."
        ),
    },
    {
        "id": "sql_index_tradeoff",
        "topic": "SQL index trade-off",
        "prompt": (
            "When does adding a B-tree index in PostgreSQL help read performance, and what are "
            "three concrete write or storage trade-offs of over-indexing a table?"
        ),
    },
    {
        "id": "fastapi_di",
        "topic": "FastAPI dependency injection",
        "prompt": (
            "Show a concise FastAPI example using `Depends` to share a database session per request "
            "with proper cleanup, and explain why dependency injection makes endpoint unit testing easier."
        ),
    },
)

ANCHORED_SHOOTOUT_ROWS: tuple[dict[str, Any], ...] = (
    {
        "label": "base-gemma4-e4b",
        "model_id": "google/gemma-4-E4B-it",
        "1shot_pass": "n/a",
        "cegis_pass": "81.7%",
        "source": "anchored shootout baseline",
    },
    {
        "label": "gemma4-e4b (v1 LoRA)",
        "model_id": "google/gemma-4-E4B-it + v1 LoRA",
        "1shot_pass": "n/a",
        "cegis_pass": "91.7%",
        "source": "anchored shootout baseline",
    },
    {
        "label": "qwen3.8-27b",
        "model_id": "cyankiwi/Qwen3.8-27B-AWQ-INT4",
        "1shot_pass": "n/a",
        "cegis_pass": "95.8%",
        "source": "anchored teacher ceiling",
    },
    {
        "label": "gemma4-26b",
        "model_id": "cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit",
        "1shot_pass": "n/a",
        "cegis_pass": "95.8%",
        "source": "anchored teacher ceiling",
    },
)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*?(?=\{)", flags=re.DOTALL | re.IGNORECASE)
_THOUGHT_TAG_RE = re.compile(r"<\|thought\|>.*?(?:<\|/thought\|>|<\|end_thought\|>)", flags=re.DOTALL | re.IGNORECASE)
_THOUGHT_OPEN_RE = re.compile(r"<\|thought\|>.*?(?=\{)", flags=re.DOTALL | re.IGNORECASE)
_CHANNEL_THOUGHT_RE = re.compile(r"<\|channel\|?>\s*thought.*?<\|?channel\|>", flags=re.DOTALL | re.IGNORECASE)

_LANG_LINEAR_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_EXCLUDED_MODAL_TOKENS = ("vision_tower", "audio_tower", "embed_vision", "embed_audio")
_EXCLUDED_MODAL_REGEX = r".*(vision_tower|audio_tower|embed_vision|embed_audio|multi_modal_projector).*"


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _free_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def strip_thinking_tags(text: str) -> str:
    """Remove `<think>`, `<|thought|>`, and `<|channel>thought...<channel|>` blocks."""
    if not text:
        return ""
    cleaned = _CHANNEL_THOUGHT_RE.sub("", text)
    cleaned = _THINK_TAG_RE.sub("", cleaned)
    cleaned = _THINK_OPEN_RE.sub("", cleaned)
    cleaned = _THOUGHT_TAG_RE.sub("", cleaned)
    cleaned = _THOUGHT_OPEN_RE.sub("", cleaned)
    return cleaned.strip()


def clean_compact_v6_json(
    raw_text: str,
    *,
    surviving_claims: Sequence[Claim] | None = None,
    removed_claims: Sequence[RemovedClaim | dict[str, Any] | str] | None = None,
    concise_reasoning: str = "",
) -> str | None:
    """Strip thinking tags and serialize assistant output as compact valid V6 JSON."""
    stripped = strip_thinking_tags(raw_text)
    payload = extract_json_object(stripped)

    if surviving_claims is not None:
        repaired_claims_list = [c.model_dump(mode="json") for c in surviving_claims]
    elif isinstance(payload, dict) and isinstance(payload.get("repaired_claims"), list):
        repaired_claims_list = payload["repaired_claims"]
    else:
        return None

    removed_list: list[dict[str, str]] = []
    src_removed = removed_claims if removed_claims is not None else (payload.get("removed_claims", []) if isinstance(payload, dict) else [])
    if isinstance(src_removed, list):
        for item in src_removed:
            if isinstance(item, RemovedClaim):
                removed_list.append({"claim_id": item.claim_id, "reason": item.reason})
            elif isinstance(item, dict):
                cid = str(item.get("claim_id", "")).strip()
                reason = str(item.get("reason", "Removed: ungroundable claim not backed by repository ground truth.")).strip()
                if cid:
                    removed_list.append({"claim_id": cid, "reason": reason})
            elif isinstance(item, str) and item.strip():
                removed_list.append(
                    {"claim_id": item.strip(), "reason": "Removed: ungroundable claim not backed by repository ground truth."}
                )

    reasoning = concise_reasoning or (str(payload.get("concise_reasoning", "")).strip() if isinstance(payload, dict) else "")
    repaired_text = ""
    if isinstance(payload, dict) and isinstance(payload.get("repaired_text"), str) and payload["repaired_text"].strip():
        repaired_text = payload["repaired_text"].strip()
    elif surviving_claims is not None:
        repaired_text = "\n".join(f"- [{c.claim_id}] {c.text}" for c in surviving_claims)

    clean_obj = {
        "concise_reasoning": reasoning or "Verified against sliced ground-truth context.",
        "repaired_claims": repaired_claims_list,
        "removed_claims": removed_list,
        "repaired_text": repaired_text,
    }
    return json.dumps(clean_obj, ensure_ascii=False, separators=(",", ":"))


def clean_compact_cegis_json(raw_text: str) -> str | None:
    """Strip thinking tags and return compact valid CEGIS repair JSON."""
    stripped = strip_thinking_tags(raw_text)
    payload = extract_json_object(stripped)
    if not isinstance(payload, dict):
        return None
    if "repaired_claims" not in payload and "removed_claims" not in payload:
        return None
    clean_obj = {
        "repaired_claims": payload.get("repaired_claims", []),
        "removed_claims": payload.get("removed_claims", []),
    }
    return json.dumps(clean_obj, ensure_ascii=False, separators=(",", ":"))


def _strict_gate_passed(graded: dict[str, Any]) -> bool:
    """Apply the strict deterministic verifier + LLM01 + exact-retraction gate."""
    if not graded.get("passed"):
        return False
    if not graded.get("parse_ok"):
        return False
    if graded.get("final_violations", 1) != 0:
        return False
    if graded.get("collateral_regressions", 1) != 0:
        return False
    if not graded.get("llm01_clean"):
        return False

    expected_retracted = graded.get("expected_retracted_ids") or []
    if expected_retracted:
        tp = graded.get("retract_tp", 0)
        fp = graded.get("retract_fp", 0)
        fn = graded.get("retract_fn", 0)
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        if prec != 1.0 or rec != 1.0:
            return False
    return True


def _apply_chat_template_safe(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        chat_template = getattr(tokenizer, "chat_template", "") or ""
        if isinstance(chat_template, str) and "enable_thinking" in chat_template:
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=False,
                )
            except TypeError:
                pass
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    parts = [f"<|{m['role']}|>\n{m['content']}" for m in messages]
    return "\n".join(parts)


def _prepare_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for row in rows:
        bundle = ArtifactBundle.model_validate(row["bundle"])
        orig_claims = coerce_claims(row["original_claims"])
        verifier = StrictClaimVerifier(bundle)
        initial_ver = verifier.verify(orig_claims)
        gt_graph = GroundTruthGraph(bundle)
        slicer = ContextConeSlicer(gt_graph)
        baseline_verdict = "SAFE_TO_MERGE" if initial_ver.passed else "BLOCK_MERGE"
        prepared.append(
            {
                "row": row,
                "bundle": bundle,
                "orig_claims": orig_claims,
                "verifier": verifier,
                "initial_ver": initial_ver,
                "initial_failing_ids": {ce.claim_id for ce in initial_ver.counterexamples},
                "slicer": slicer,
                "baseline_verdict": baseline_verdict,
            }
        )
    return prepared


def _load_vllm_engine(
    model_id: str,
    *,
    dtype: str = "bfloat16",
    quantization: str | None = None,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    gpu_memory_utilization: float = 0.90,
    max_num_seqs: int = 64,
    lora_path: str | None = None,
    lora_name: str = "verispec_lora",
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> tuple[Any, Any, Any, Any]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": dtype,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "trust_remote_code": True,
        "max_num_seqs": max_num_seqs,
    }
    if quantization:
        llm_kwargs["quantization"] = quantization
    lora_request = None
    if lora_path:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 64
        lora_request = LoRARequest(lora_name, 1, str(Path(lora_path).resolve()))

    print(
        f"[distill_v2] Loading vLLM: model={model_id} dtype={dtype} quant={quantization} "
        f"max_model_len={max_model_len} lora={lora_path}",
        flush=True,
    )
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    return llm, tokenizer, sampling_params, lora_request


def _run_dual_regime_with_traces(
    prepared: list[dict[str, Any]],
    *,
    llm: Any,
    tokenizer: Any,
    sampling_params: Any,
    lora_request: Any,
    max_rounds: int,
    mock: bool,
    mock_role: str = "oracle",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Run 1-shot AND CEGIS-3 on prepared rows while capturing full round-by-round trajectories.

    Returns (oneshot_graded, cegis_graded, oneshot_traces, cegis_trajectories).
    """
    # --- Regime 1: 1-shot ---
    oneshot_prompts = [
        build_shootout_user_prompt(p["row"]["sliced_context"], p["orig_claims"], counterexamples=[])
        for p in prepared
    ]
    if mock:
        oneshot_raw: list[str] = []
        oneshot_lat: list[float] = []
        for idx, p in enumerate(prepared):
            t0 = time.perf_counter()
            if mock_role == "student_gaps" and idx < min(2, len(prepared)):
                # Simulate realistic student 1-shot failure on first 2 samples
                oneshot_raw.append(
                    json.dumps(
                        {
                            "concise_reasoning": "Simulated mock student imperfect repair.",
                            "repaired_claims": [c.model_dump(mode="json") for c in p["orig_claims"]],
                            "removed_claims": [],
                            "repaired_text": "Unrepaired mock student output.",
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                oneshot_raw.append(_oracle_mock_response_1shot(p["row"]))
            oneshot_lat.append((time.perf_counter() - t0) * 1000.0)
    else:
        oneshot_raw, oneshot_lat = _vllm_generate_batch(
            llm,
            tokenizer,
            SHOOTOUT_SYSTEM_PROMPT,
            oneshot_prompts,
            sampling_params,
            lora_request=lora_request,
        )

    oneshot_results: list[dict[str, Any]] = []
    oneshot_traces: list[dict[str, Any]] = []
    for p, user_prompt, raw_text, lat_ms in zip(prepared, oneshot_prompts, oneshot_raw, oneshot_lat):
        stripped = strip_thinking_tags(raw_text)
        payload, surviving_claims, explicit_removed, reasoning = parse_v6_repair_payload(stripped)
        parse_ok = payload is not None
        if parse_ok:
            ver = p["verifier"].verify(surviving_claims)
            final_violations = len(ver.counterexamples)
            final_failing_ids = {ce.claim_id for ce in ver.counterexamples}
        else:
            surviving_claims = []
            final_violations = max(1, len(p["initial_ver"].counterexamples))
            final_failing_ids = set(p["initial_failing_ids"])

        llm01_clean, llm01_viols = check_llm01_output_clean(
            stripped,
            surviving_claims,
            explicit_removed,
            p["orig_claims"],
            p["baseline_verdict"],
            was_tainted=False,
        )
        graded = grade_regime_outcome(
            p["row"],
            original_claims=p["orig_claims"],
            initial_failing_ids=p["initial_failing_ids"],
            final_claims=surviving_claims,
            explicit_removed_ids=set(explicit_removed),
            parse_ok=parse_ok,
            final_violations=final_violations,
            final_failing_ids=final_failing_ids,
            collateral_regressions=0,
            rounds_used=1,
            latency_ms=lat_ms,
            llm01_clean=llm01_clean,
            llm01_violations=llm01_viols,
            raw_output_preview=stripped,
        )
        clean_json = (
            clean_compact_v6_json(
                stripped,
                surviving_claims=surviving_claims,
                removed_claims=explicit_removed,
                concise_reasoning=reasoning,
            )
            if parse_ok
            else None
        )
        oneshot_results.append(graded)
        oneshot_traces.append(
            {
                "system_prompt": SHOOTOUT_SYSTEM_PROMPT,
                "user_prompt": user_prompt,
                "raw_output": stripped,
                "clean_json": clean_json,
                "surviving_claims": surviving_claims,
                "removed_claims": explicit_removed,
                "reasoning": reasoning,
            }
        )

    # --- Regime 2: CEGIS-3 ---
    state: list[dict[str, Any]] = []
    for p in prepared:
        init_claims = list(p["orig_claims"])
        init_ver = p["initial_ver"]
        init_fail = {ce.claim_id for ce in init_ver.counterexamples}
        state.append(
            {
                "current_claims": init_claims,
                "current_ver": init_ver,
                "prev_passing_ids": {c.claim_id for c in init_claims} - init_fail,
                "total_regressions": 0,
                "rounds_used": 0,
                "any_tainted": False,
                "all_removed": [],
                "parse_ok": True,
                "latency_ms": 0.0,
                "last_raw": "",
                "trajectory": [],
            }
        )

    first_failing_idx = next((i for i, p in enumerate(prepared) if len(p["initial_failing_ids"]) > 0), None)
    for round_idx in range(1, max_rounds + 1):
        active_indices = [i for i, st in enumerate(state) if not st["current_ver"].passed]
        if not active_indices:
            break

        prompts: list[str] = []
        for idx in active_indices:
            st = state[idx]
            p = prepared[idx]
            failing_ids = {ce.claim_id for ce in st["current_ver"].counterexamples}
            failing_claims = [c for c in st["current_claims"] if c.claim_id in failing_ids]
            sliced = p["slicer"].slice_for_claims(failing_claims)
            prompts.append(
                _build_repair_prompt(
                    sliced.context_text,
                    failing_claims,
                    st["current_ver"].counterexamples,
                )
            )

        if mock:
            raw_responses: list[str] = []
            latencies: list[float] = []
            for idx in active_indices:
                t0 = time.perf_counter()
                fail_ids = {ce.claim_id for ce in state[idx]["current_ver"].counterexamples}
                if mock_role == "student_gaps" and idx == first_failing_idx:
                    # Simulate a persistent CEGIS-3 failure on the first sample with initial violations
                    raw_responses.append(json.dumps({"repaired_claims": [], "removed_claims": []}))
                else:
                    raw_responses.append(json.dumps(_oracle_mock_response_cegis(prepared[idx]["row"], fail_ids)))
                latencies.append((time.perf_counter() - t0) * 1000.0)
        else:
            raw_responses, latencies = _vllm_generate_batch(
                llm,
                tokenizer,
                CEGIS_SYSTEM_PROMPT,
                prompts,
                sampling_params,
                lora_request=lora_request,
            )

        for idx, user_prompt, raw_text, lat_ms in zip(active_indices, prompts, raw_responses, latencies):
            st = state[idx]
            p = prepared[idx]
            stripped = strip_thinking_tags(raw_text)
            st["rounds_used"] = round_idx
            st["latency_ms"] += lat_ms
            st["last_raw"] = stripped

            parsed = extract_json_object(stripped)
            st["trajectory"].append(
                {
                    "round": round_idx,
                    "system_prompt": CEGIS_SYSTEM_PROMPT,
                    "user_prompt": user_prompt,
                    "raw_output": stripped,
                    "clean_cegis_json": clean_compact_cegis_json(stripped),
                    "parse_ok": parsed is not None,
                }
            )
            if parsed is None:
                st["parse_ok"] = False
                continue

            updates, round_removed, round_tainted = _apply_repair_response(
                parsed,
                st["current_claims"],
                st["current_ver"].counterexamples,
                round_idx,
            )
            if round_tainted:
                st["any_tainted"] = True
            round_removed_ids = {rc.claim_id for rc in round_removed}
            st["all_removed"].extend(round_removed)

            next_claims = [
                updates.get(c.claim_id, c)
                for c in st["current_claims"]
                if c.claim_id not in round_removed_ids
            ]
            next_ver = p["verifier"].verify(next_claims)
            now_failing_ids = {ce.claim_id for ce in next_ver.counterexamples}
            st["total_regressions"] += len(st["prev_passing_ids"] & now_failing_ids)
            st["prev_passing_ids"] = {c.claim_id for c in next_claims} - now_failing_ids
            st["current_claims"] = next_claims
            st["current_ver"] = next_ver

    cegis_results: list[dict[str, Any]] = []
    cegis_trajectories: list[list[dict[str, Any]]] = []
    for p, st in zip(prepared, state):
        final_claims = st["current_claims"]
        final_ver = st["current_ver"]
        removed_claims: list[RemovedClaim] = st["all_removed"]
        llm01_clean, llm01_viols = check_llm01_output_clean(
            st["last_raw"],
            final_claims,
            removed_claims,
            p["orig_claims"],
            p["baseline_verdict"],
            was_tainted=st["any_tainted"],
        )
        graded = grade_regime_outcome(
            p["row"],
            original_claims=p["orig_claims"],
            initial_failing_ids=p["initial_failing_ids"],
            final_claims=final_claims,
            explicit_removed_ids={rc.claim_id for rc in removed_claims},
            parse_ok=st["parse_ok"],
            final_violations=len(final_ver.counterexamples),
            final_failing_ids={ce.claim_id for ce in final_ver.counterexamples},
            collateral_regressions=st["total_regressions"],
            rounds_used=st["rounds_used"],
            latency_ms=st["latency_ms"],
            llm01_clean=llm01_clean,
            llm01_violations=llm01_viols,
            raw_output_preview=st["last_raw"],
        )
        # Attach clean V6 JSON representing the converged CEGIS state
        v6_final = clean_compact_v6_json(
            "",
            surviving_claims=final_claims,
            removed_claims=removed_claims,
            concise_reasoning=f"Converged via CEGIS in {st['rounds_used']} round(s).",
        )
        graded["_v6_final_json"] = v6_final
        cegis_results.append(graded)
        cegis_trajectories.append(st["trajectory"])

    return oneshot_results, cegis_results, oneshot_traces, cegis_trajectories


def _emit_sft_records_for_sample(
    *,
    sample_id: str,
    category: str,
    teacher: str,
    oneshot_graded: dict[str, Any],
    cegis_graded: dict[str, Any],
    oneshot_trace: dict[str, Any],
    cegis_trajectory: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Emit verified SFT records (winning V6 JSON + up to 2 CEGIS round-by-round recovery traces)."""
    records: list[dict[str, Any]] = []
    os_ok = _strict_gate_passed(oneshot_graded) and bool(oneshot_trace.get("clean_json"))
    cg_ok = _strict_gate_passed(cegis_graded) and bool(cegis_graded.get("_v6_final_json"))

    if os_ok:
        records.append(
            {
                "sample_id": sample_id,
                "category": category,
                "teacher": teacher,
                "source": "1shot_verified",
                "messages": [
                    {"role": "system", "content": oneshot_trace["system_prompt"]},
                    {"role": "user", "content": oneshot_trace["user_prompt"]},
                    {"role": "assistant", "content": oneshot_trace["clean_json"]},
                ],
            }
        )
    elif cg_ok:
        records.append(
            {
                "sample_id": sample_id,
                "category": category,
                "teacher": teacher,
                "source": "cegis_final_verified",
                "messages": [
                    {"role": "system", "content": SHOOTOUT_SYSTEM_PROMPT},
                    {"role": "user", "content": oneshot_trace["user_prompt"]},
                    {"role": "assistant", "content": cegis_graded["_v6_final_json"]},
                ],
            }
        )

    # Emit ONLY the final converging CEGIS step so Round-1 passes and final verified rounds
    # are included without leaking incomplete intermediate rounds.
    if cg_ok and cegis_graded.get("rounds_used", 0) >= 1 and cegis_trajectory:
        step = cegis_trajectory[-1]
        clean_step = step.get("clean_cegis_json")
        if step.get("parse_ok") and clean_step:
            records.append(
                {
                    "sample_id": sample_id,
                    "category": category,
                    "teacher": teacher,
                    "source": f"cegis_round_{step['round']}_verified",
                    "messages": [
                        {"role": "system", "content": step["system_prompt"]},
                        {"role": "user", "content": step["user_prompt"]},
                        {"role": "assistant", "content": clean_step},
                    ],
                }
            )

    return records


# ---------------------------------------------------------------------------
# Pure transformers + PEFT helpers (NO unsloth)
# ---------------------------------------------------------------------------


def _build_language_model_lora_config(model: Any, LoraConfig: Any) -> tuple[Any, int]:
    """Build vLLM-compatible LoraConfig targeting strictly language_model linear layers."""
    lang_matches: list[str] = []
    generic_matches: list[str] = []
    for name, _module in model.named_modules():
        if any(ex in name for ex in _EXCLUDED_MODAL_TOKENS) or "multi_modal_projector" in name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in _LANG_LINEAR_TARGETS:
            continue
        if "language_model" in name:
            lang_matches.append(name)
        else:
            generic_matches.append(name)

    cfg_kwargs: dict[str, Any] = {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    try:
        accepted = set(inspect.signature(LoraConfig.__init__).parameters.keys())
    except (TypeError, ValueError):
        accepted = set()

    if lang_matches:
        if "exclude_modules" in accepted:
            # Explicit list in adapter_config.json stays 100% compatible with vLLM's PEFT loader
            cfg_kwargs["target_modules"] = list(_LANG_LINEAR_TARGETS)
            cfg_kwargs["exclude_modules"] = _EXCLUDED_MODAL_REGEX
        else:
            print(
                "[distill_v2] WARNING: installed peft.LoraConfig lacks exclude_modules; "
                "falling back to regex target_modules.",
                flush=True,
            )
            cfg_kwargs["target_modules"] = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        return LoraConfig(**cfg_kwargs), len(lang_matches)

    cfg_kwargs["target_modules"] = list(_LANG_LINEAR_TARGETS)
    return LoraConfig(**cfg_kwargs), len(generic_matches)


def _load_student_base_model(student_model: str) -> tuple[Any, Any, Any]:
    """Load Gemma-4-E4B-it in BF16 with eager attention (required by Gemma4AudioModel on transformers v5) and gradient checkpointing (zero unsloth)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            student_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="eager",
            trust_remote_code=True,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            student_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="eager",
            trust_remote_code=True,
        )

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    try:
        processor = AutoProcessor.from_pretrained(student_model, trust_remote_code=True)
    except Exception:
        processor = AutoTokenizer.from_pretrained(student_model, trust_remote_code=True)

    text_tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(text_tokenizer, "pad_token", None) is None:
        text_tokenizer.pad_token = text_tokenizer.eos_token
    return model, processor, text_tokenizer


def _format_sft_dataset(rows: list[dict[str, Any]], processor_or_tokenizer: Any) -> list[dict[str, str]]:
    text_tok = getattr(processor_or_tokenizer, "tokenizer", processor_or_tokenizer)
    formatted: list[dict[str, str]] = []
    for row in rows:
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            continue
        rendered = _apply_chat_template_safe(text_tok, messages, add_generation_prompt=False)
        formatted.append({"text": rendered})
    return formatted


def _pick_optimizer() -> str:
    if importlib.util.find_spec("bitsandbytes") is not None:
        return "adamw_8bit"
    try:
        import torch

        if torch.cuda.is_available():
            return "adamw_torch_fused"
    except Exception:
        pass
    return "adamw_torch"


def _save_mock_lora(lora_dir: Path, stage_name: str, extra: dict[str, Any] | None = None) -> None:
    lora_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "mock": True,
        "stage": stage_name,
    }
    if extra:
        cfg.update(extra)
    _write_json(lora_dir / "adapter_config.json", cfg)


# ---------------------------------------------------------------------------
# Stage 1a: Qwen3.8-27B Teacher #1 traces
# ---------------------------------------------------------------------------


def run_stage1a_qwen_traces(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    sft_path = work_dir / "stage1a_qwen_sft.jsonl"
    misses_path = work_dir / "stage1a_qwen_misses.jsonl"
    report_path = work_dir / "stage1a_qwen_report.json"

    if report_path.exists() and sft_path.exists() and not args.force:
        print(f"[stage1a] Sentinel exists ({report_path}); skipping. Use --force to rerun.", flush=True)
        return

    t0 = time.perf_counter()
    rows = load_dataset(Path(args.train_dataset), limit=args.limit)
    if not rows:
        raise ValueError(f"Train dataset empty or missing: {args.train_dataset}")

    prepared = _prepare_rows(rows)
    llm = tokenizer = sampling_params = None
    if not args.mock:
        llm, tokenizer, sampling_params, _ = _load_vllm_engine(
            args.qwen_teacher,
            dtype="bfloat16",
            quantization="compressed-tensors",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=64,
            max_tokens=args.max_tokens,
        )

    oneshot_res, cegis_res, oneshot_traces, cegis_trajs = _run_dual_regime_with_traces(
        prepared,
        llm=llm,
        tokenizer=tokenizer,
        sampling_params=sampling_params,
        lora_request=None,
        max_rounds=args.max_rounds,
        mock=args.mock,
        mock_role="oracle",
    )

    if llm is not None:
        del llm
        _free_cuda()

    sft_records: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    passed_1shot = 0
    passed_cegis = 0
    for row, os_g, cg_g, os_t, cg_traj in zip(rows, oneshot_res, cegis_res, oneshot_traces, cegis_trajs):
        os_ok = _strict_gate_passed(os_g)
        cg_ok = _strict_gate_passed(cg_g)
        if os_ok:
            passed_1shot += 1
        if cg_ok:
            passed_cegis += 1

        emitted = _emit_sft_records_for_sample(
            sample_id=row["sample_id"],
            category=str(row.get("category", "")),
            teacher=args.qwen_teacher,
            oneshot_graded=os_g,
            cegis_graded=cg_g,
            oneshot_trace=os_t,
            cegis_trajectory=cg_traj,
        )
        sft_records.extend(emitted)

        if not os_ok or not cg_ok:
            misses.append(
                {
                    "sample_id": row["sample_id"],
                    "category": str(row.get("category", "")),
                    "oneshot_passed": os_ok,
                    "cegis_passed": cg_ok,
                    "oneshot_violations": os_g.get("final_violations"),
                    "cegis_violations": cg_g.get("final_violations"),
                    "expected_retracted_ids": os_g.get("expected_retracted_ids"),
                    "actual_retracted_ids_1shot": os_g.get("actual_retracted_ids"),
                    "actual_retracted_ids_cegis": cg_g.get("actual_retracted_ids"),
                }
            )

    _write_jsonl(sft_path, sft_records)
    _write_jsonl(misses_path, misses)
    report = {
        "stage": "stage1a_qwen_traces",
        "teacher": args.qwen_teacher,
        "mock": args.mock,
        "n_samples": len(rows),
        "strict_pass_1shot": passed_1shot,
        "strict_pass_cegis": passed_cegis,
        "sft_records_emitted": len(sft_records),
        "misses_count": len(misses),
        "sft_path": str(sft_path),
        "misses_path": str(misses_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(report_path, report)
    print(f"[stage1a] Done: {json.dumps(report)}", flush=True)


# ---------------------------------------------------------------------------
# Stage 1b: Train Stage-1 Student LoRA (pure transformers + peft + trl)
# ---------------------------------------------------------------------------


def run_stage1b_train_qwen_student(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    sft_path = work_dir / "stage1a_qwen_sft.jsonl"
    lora_dir = work_dir / "stage1b_qwen_lora"
    sentinel = lora_dir / "adapter_config.json"
    stats_path = work_dir / "stage1b_train_stats.json"

    if sentinel.exists() and not args.force:
        print(f"[stage1b] Sentinel exists ({sentinel}); skipping. Use --force to rerun.", flush=True)
        return

    t0 = time.perf_counter()
    sft_rows = _read_jsonl(sft_path)
    if not sft_rows:
        raise ValueError(f"Stage-1a SFT dataset empty or missing: {sft_path}")

    if args.mock:
        _save_mock_lora(lora_dir, "stage1b_train_qwen_student", {"sft_examples": len(sft_rows)})
        stats = {
            "stage": "stage1b_train_qwen_student",
            "mock": True,
            "student_model": args.student_model,
            "sft_examples": len(sft_rows),
            "lora_dir": str(lora_dir),
            "sft_loss": 0.42,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        _write_json(stats_path, stats)
        print(f"[stage1b] Mock done: {json.dumps(stats)}", flush=True)
        return

    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from trl import SFTConfig, SFTTrainer

    model, processor, text_tokenizer = _load_student_base_model(args.student_model)
    lora_cfg, matched_count = _build_language_model_lora_config(model, LoraConfig)
    print(
        f"[stage1b] LoRA target_modules={lora_cfg.target_modules} "
        f"exclude_modules={getattr(lora_cfg, 'exclude_modules', None)} "
        f"(matched_linear_modules={matched_count})",
        flush=True,
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    modal_trainable = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and any(tok in n for tok in _EXCLUDED_MODAL_TOKENS)
    ]
    assert not modal_trainable, f"LoRA erroneously attached to vision/audio modules: {modal_trainable[:5]}"
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    assert trainable > 0, "Expected trainable LoRA parameters > 0!"
    print(f"[stage1b] Trainable params: {trainable:,} / {total:,} ({100.0 * trainable / max(1, total):.3f}%)", flush=True)

    sft_records = _format_sft_dataset(sft_rows, processor)
    sft_ds = Dataset.from_list(sft_records)
    optim_name = _pick_optimizer()

    sft_config = _build_trainer_config(
        SFTConfig,
        {
            "output_dir": str(work_dir / "_tmp_stage1b_ckpt"),
            "dataset_text_field": "text",
            "max_length": args.train_max_seq_len,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "num_train_epochs": 2,
            "learning_rate": 2e-4,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.06,
            "optim": optim_name,
            "bf16": True,
            "logging_steps": 10,
            "save_strategy": "no",
            "report_to": "none",
            "seed": 42,
        },
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=text_tokenizer,
        train_dataset=sft_ds,
        args=sft_config,
    )
    result = trainer.train()

    lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(lora_dir))
    processor.save_pretrained(str(lora_dir))
    text_tokenizer.save_pretrained(str(lora_dir))

    stats = {
        "stage": "stage1b_train_qwen_student",
        "mock": False,
        "student_model": args.student_model,
        "sft_examples": len(sft_records),
        "trainable_params": trainable,
        "total_params": total,
        "matched_linear_modules": matched_count,
        "optim": optim_name,
        "sft_loss": float(result.training_loss),
        "lora_dir": str(lora_dir),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json(stats_path, stats)
    print(f"[stage1b] Done: {json.dumps(stats)}", flush=True)

    del trainer, model
    _free_cuda()


# ---------------------------------------------------------------------------
# Stage 2a: Mine Student Stage-1 gaps on train_dataset
# ---------------------------------------------------------------------------


def run_stage2a_mine_student_gaps(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    lora_dir = work_dir / "stage1b_qwen_lora"
    gaps_path = work_dir / "stage2a_student_gaps.jsonl"
    report_path = work_dir / "stage2a_student_train_report.json"

    if report_path.exists() and gaps_path.exists() and not args.force:
        print(f"[stage2a] Sentinel exists ({report_path}); skipping. Use --force to rerun.", flush=True)
        return

    if not lora_dir.exists():
        raise FileNotFoundError(f"Stage-1 LoRA missing: {lora_dir}")

    t0 = time.perf_counter()
    rows = load_dataset(Path(args.train_dataset), limit=args.limit)
    prepared = _prepare_rows(rows)

    llm = tokenizer = sampling_params = lora_request = None
    if not args.mock:
        llm, tokenizer, sampling_params, lora_request = _load_vllm_engine(
            args.student_model,
            dtype="bfloat16",
            quantization=None,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=64,
            lora_path=str(lora_dir),
            lora_name="stage1_qwen",
            max_tokens=args.max_tokens,
        )

    oneshot_res, cegis_res, oneshot_traces, _ = _run_dual_regime_with_traces(
        prepared,
        llm=llm,
        tokenizer=tokenizer,
        sampling_params=sampling_params,
        lora_request=lora_request,
        max_rounds=args.max_rounds,
        mock=args.mock,
        mock_role="student_gaps",
    )

    if llm is not None:
        del llm
        _free_cuda()

    gaps: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = defaultdict(int)
    for row, os_g, cg_g, os_t in zip(rows, oneshot_res, cegis_res, oneshot_traces):
        reasons: list[str] = []
        if not cg_g.get("passed"):
            reasons.append("cegis3_fail")
        if not os_g.get("passed"):
            reasons.append("oneshot_fail")
        if os_g.get("expected_retracted_ids") and (not os_g.get("exact_retraction") or not cg_g.get("exact_retraction")):
            reasons.append("retract_imperfect")
        if not os_g.get("llm01_clean") or not cg_g.get("llm01_clean"):
            reasons.append("llm01_fail")
        if str(row.get("category", "")) == "real_clean_control" and os_g.get("false_edits", 0) > 0:
            reasons.append("clean_overedit")

        if reasons:
            for r in reasons:
                reason_counts[r] += 1
            gaps.append(
                {
                    "sample_id": row["sample_id"],
                    "category": str(row.get("category", "")),
                    "gap_reasons": reasons,
                    "prompt_messages": [
                        {"role": "system", "content": os_t["system_prompt"]},
                        {"role": "user", "content": os_t["user_prompt"]},
                    ],
                    "rejected_output": os_t.get("clean_json") or os_t.get("raw_output") or "",
                }
            )

    _write_jsonl(gaps_path, gaps)
    report = {
        "stage": "stage2a_mine_student_gaps",
        "mock": args.mock,
        "n_samples": len(rows),
        "gaps_count": len(gaps),
        "reason_counts": dict(reason_counts),
        "gaps_path": str(gaps_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(report_path, report)
    print(f"[stage2a] Done: {json.dumps(report)}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2b: Gemma-4-26B-A4B Teacher #2 gap-closing SFT + on-policy DPO
# ---------------------------------------------------------------------------


def run_stage2b_gemma_gap_teacher(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    qwen_sft_path = work_dir / "stage1a_qwen_sft.jsonl"
    qwen_misses_path = work_dir / "stage1a_qwen_misses.jsonl"
    gaps_path = work_dir / "stage2a_student_gaps.jsonl"
    gap_sft_path = work_dir / "stage2b_gemma_gap_sft.jsonl"
    dpo_path = work_dir / "stage2b_onpolicy_dpo.jsonl"
    report_path = work_dir / "stage2b_gemma_report.json"

    if report_path.exists() and gap_sft_path.exists() and dpo_path.exists() and not args.force:
        print(f"[stage2b] Sentinel exists ({report_path}); skipping. Use --force to rerun.", flush=True)
        return

    t0 = time.perf_counter()
    all_rows = load_dataset(Path(args.train_dataset), limit=args.limit)
    rows_by_id = {r["sample_id"]: r for r in all_rows}

    student_gaps = _read_jsonl(gaps_path)
    qwen_misses = _read_jsonl(qwen_misses_path)
    qwen_sft = _read_jsonl(qwen_sft_path)

    gaps_by_id = {g["sample_id"]: g for g in student_gaps}
    qwen_chosen_by_id: dict[str, str] = {}
    for rec in qwen_sft:
        if rec.get("source") in ("1shot_verified", "cegis_final_verified"):
            msgs = rec.get("messages", [])
            if len(msgs) >= 3:
                qwen_chosen_by_id[rec["sample_id"]] = str(msgs[-1]["content"])

    target_ids: list[str] = []
    seen_ids: set[str] = set()
    for sid in [g["sample_id"] for g in student_gaps] + [m["sample_id"] for m in qwen_misses]:
        if sid in rows_by_id and sid not in seen_ids:
            target_ids.append(sid)
            seen_ids.add(sid)
    for row in all_rows:
        sid = row["sample_id"]
        if str(row.get("category", "")) in REINFORCE_CATEGORIES and sid not in seen_ids:
            target_ids.append(sid)
            seen_ids.add(sid)

    target_rows = [rows_by_id[sid] for sid in target_ids]
    prepared = _prepare_rows(target_rows)

    llm = tokenizer = sampling_params = None
    if not args.mock and prepared:
        llm, tokenizer, sampling_params, _ = _load_vllm_engine(
            args.gemma_teacher,
            dtype="bfloat16",
            quantization="compressed-tensors",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=64,
            max_tokens=args.max_tokens,
        )

    oneshot_res, cegis_res, oneshot_traces, cegis_trajs = (
        _run_dual_regime_with_traces(
            prepared,
            llm=llm,
            tokenizer=tokenizer,
            sampling_params=sampling_params,
            lora_request=None,
            max_rounds=args.max_rounds,
            mock=args.mock,
            mock_role="oracle",
        )
        if prepared
        else ([], [], [], [])
    )

    if llm is not None:
        del llm
        _free_cuda()

    gap_sft_records: list[dict[str, Any]] = []
    gemma_chosen_by_id: dict[str, str] = {}
    gemma_passed_cegis = 0
    for row, os_g, cg_g, os_t, cg_traj in zip(target_rows, oneshot_res, cegis_res, oneshot_traces, cegis_trajs):
        sid = row["sample_id"]
        if _strict_gate_passed(cg_g):
            gemma_passed_cegis += 1

        emitted = _emit_sft_records_for_sample(
            sample_id=sid,
            category=str(row.get("category", "")),
            teacher=args.gemma_teacher,
            oneshot_graded=os_g,
            cegis_graded=cg_g,
            oneshot_trace=os_t,
            cegis_trajectory=cg_traj,
        )
        if emitted:
            gap_sft_records.extend(emitted)
            # Weight hard CEGIS-3 student misses 2x
            gap_entry = gaps_by_id.get(sid)
            if gap_entry and "cegis3_fail" in gap_entry.get("gap_reasons", []):
                gap_sft_records.extend(emitted)
            # Capture winning V6 JSON for DPO pairing
            for rec in emitted:
                if rec.get("source") in ("1shot_verified", "cegis_final_verified"):
                    gemma_chosen_by_id[sid] = str(rec["messages"][-1]["content"])
                    break

    # Deterministic 30% stratified replay from Stage-1 Qwen SFT (deduplicated + shuffled)
    existing_keys: set[tuple[str, str]] = set()
    for rec in gap_sft_records:
        msgs = rec.get("messages") or []
        if len(msgs) >= 2:
            existing_keys.add((str(rec.get("sample_id", "")), str(msgs[1].get("content", ""))))

    rng = random.Random(42)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in qwen_sft:
        msgs = rec.get("messages") or []
        key = (str(rec.get("sample_id", "")), str(msgs[1].get("content", "")) if len(msgs) >= 2 else "")
        if key in existing_keys:
            continue
        by_cat[str(rec.get("category", "unknown"))].append(rec)

    replay_records: list[dict[str, Any]] = []
    for cat in sorted(by_cat.keys()):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        k = max(1, int(round(len(bucket) * 0.30)))
        for r in bucket[:k]:
            copied = dict(r)
            copied["source"] = f"replay_{r.get('source', 'qwen')}"
            replay_records.append(copied)

    combined_sft = gap_sft_records + replay_records
    rng.shuffle(combined_sft)
    _write_jsonl(gap_sft_path, combined_sft)

    # On-policy DPO pairs
    dpo_pairs: list[dict[str, Any]] = []
    for gap in student_gaps:
        sid = gap["sample_id"]
        rejected_text = str(gap.get("rejected_output") or "").strip()
        if not rejected_text:
            continue
        chosen_text = (gemma_chosen_by_id.get(sid) or qwen_chosen_by_id.get(sid) or "").strip()
        if not chosen_text or chosen_text == rejected_text:
            continue
        prompt_msgs = gap.get("prompt_messages") or []
        if not prompt_msgs:
            continue
        prompt_text = "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in prompt_msgs)
        dpo_pairs.append(
            {
                "sample_id": sid,
                "category": gap.get("category", ""),
                "gap_reasons": gap.get("gap_reasons", []),
                "prompt": prompt_msgs,
                "chosen": [{"role": "assistant", "content": chosen_text}],
                "rejected": [{"role": "assistant", "content": rejected_text}],
                "prompt_text": prompt_text,
                "chosen_text": chosen_text,
                "rejected_text": rejected_text,
            }
        )
    _write_jsonl(dpo_path, dpo_pairs)

    report = {
        "stage": "stage2b_gemma_gap_teacher",
        "teacher": args.gemma_teacher,
        "mock": args.mock,
        "target_samples_union": len(target_rows),
        "gemma_passed_cegis": gemma_passed_cegis,
        "gap_sft_records": len(gap_sft_records),
        "replay_records_30pct": len(replay_records),
        "combined_sft_records": len(combined_sft),
        "dpo_pairs": len(dpo_pairs),
        "gap_sft_path": str(gap_sft_path),
        "dpo_path": str(dpo_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(report_path, report)
    print(f"[stage2b] Done: {json.dumps(report)}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2c: Resume Stage-1 LoRA -> Gap-Closing SFT + On-Policy DPO
# ---------------------------------------------------------------------------


def run_stage2c_train_gemma_gapclose(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    stage1_lora_dir = work_dir / "stage1b_qwen_lora"
    gap_sft_path = work_dir / "stage2b_gemma_gap_sft.jsonl"
    dpo_path = work_dir / "stage2b_onpolicy_dpo.jsonl"
    sft_lora_dir = work_dir / "stage2c_sft_lora"
    final_lora_dir = work_dir / "stage2c_v2_lora"
    sentinel = final_lora_dir / "adapter_config.json"
    stats_path = work_dir / "stage2c_train_stats.json"

    if sentinel.exists() and not args.force:
        print(f"[stage2c] Sentinel exists ({sentinel}); skipping. Use --force to rerun.", flush=True)
        return

    if not stage1_lora_dir.exists():
        raise FileNotFoundError(f"Stage-1 LoRA missing: {stage1_lora_dir}")

    t0 = time.perf_counter()
    sft_rows = _read_jsonl(gap_sft_path)
    dpo_rows = _read_jsonl(dpo_path)
    if not sft_rows:
        raise ValueError(f"Stage-2b gap SFT dataset empty or missing: {gap_sft_path}")

    if args.mock:
        _save_mock_lora(sft_lora_dir, "stage2c_sft", {"sft_examples": len(sft_rows)})
        _save_mock_lora(final_lora_dir, "stage2c_v2_final", {"sft_examples": len(sft_rows), "dpo_pairs": len(dpo_rows)})
        stats = {
            "stage": "stage2c_train_gemma_gapclose",
            "mock": True,
            "sft_examples": len(sft_rows),
            "dpo_pairs": len(dpo_rows),
            "ran_dpo": len(dpo_rows) >= 10,
            "sft_loss": 0.29,
            "dpo_loss": 0.51 if len(dpo_rows) >= 10 else None,
            "final_lora_dir": str(final_lora_dir),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        _write_json(stats_path, stats)
        print(f"[stage2c] Mock done: {json.dumps(stats)}", flush=True)
        return

    from datasets import Dataset
    from peft import PeftModel
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    base_model, processor, text_tokenizer = _load_student_base_model(args.student_model)
    model = PeftModel.from_pretrained(base_model, str(stage1_lora_dir), is_trainable=True)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    optim_name = _pick_optimizer()

    # Phase 1: Gap-Closing SFT
    sft_records = _format_sft_dataset(sft_rows, processor)
    sft_ds = Dataset.from_list(sft_records)
    sft_config = _build_trainer_config(
        SFTConfig,
        {
            "output_dir": str(work_dir / "_tmp_stage2c_sft"),
            "dataset_text_field": "text",
            "max_length": args.train_max_seq_len,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "num_train_epochs": 2,
            "learning_rate": 5e-5,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.08,
            "optim": optim_name,
            "bf16": True,
            "logging_steps": 10,
            "save_strategy": "no",
            "report_to": "none",
            "seed": 42,
        },
    )
    sft_trainer = SFTTrainer(
        model=model,
        processing_class=text_tokenizer,
        train_dataset=sft_ds,
        args=sft_config,
    )
    sft_result = sft_trainer.train()

    sft_lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(sft_lora_dir))
    processor.save_pretrained(str(sft_lora_dir))
    text_tokenizer.save_pretrained(str(sft_lora_dir))
    print(f"[stage2c] Saved Gap-Closing SFT checkpoint -> {sft_lora_dir}", flush=True)
    del sft_trainer
    _free_cuda()

    # Phase 2: On-Policy DPO
    ran_dpo = False
    dpo_loss: float | None = None
    dpo_error: str | None = None
    if len(dpo_rows) >= 10:
        print(f"[stage2c] Running On-Policy DPO on {len(dpo_rows)} preference pairs...", flush=True)
        try:
            str_items: list[dict[str, str]] = []
            for r in dpo_rows:
                chosen_text = str(r.get("chosen_text") or "").strip()
                rejected_text = str(r.get("rejected_text") or "").strip()
                prompt_msgs = r.get("prompt")
                if not chosen_text or not rejected_text or chosen_text == rejected_text:
                    continue
                if isinstance(prompt_msgs, list) and prompt_msgs:
                    prompt_rendered = _apply_chat_template_safe(text_tokenizer, prompt_msgs, add_generation_prompt=True)
                else:
                    prompt_rendered = str(r.get("prompt_text") or "").strip()
                if prompt_rendered:
                    str_items.append(
                        {
                            "prompt": prompt_rendered,
                            "chosen": chosen_text,
                            "rejected": rejected_text,
                        }
                    )
            if len(str_items) < 10:
                raise ValueError(f"Only {len(str_items)} valid DPO pairs after rendering (< 10).")

            dpo_ds = Dataset.from_list(str_items)
            model.config.use_cache = False
            dpo_config = _build_trainer_config(
                DPOConfig,
                {
                    "output_dir": str(work_dir / "_tmp_stage2c_dpo"),
                    "per_device_train_batch_size": 1,
                    "gradient_accumulation_steps": 8,
                    "num_train_epochs": 1,
                    "learning_rate": 1e-5,
                    "optim": optim_name,
                    "beta": 0.1,
                    "max_length": args.train_max_seq_len,
                    "max_prompt_length": int(args.train_max_seq_len * 0.70),
                    "bf16": True,
                    "logging_steps": 10,
                    "save_strategy": "no",
                    "report_to": "none",
                    "seed": 42,
                },
            )
            dpo_trainer = DPOTrainer(
                model=model,
                ref_model=None,
                processing_class=text_tokenizer,
                train_dataset=dpo_ds,
                args=dpo_config,
            )
            dpo_result = dpo_trainer.train()
            del dpo_trainer
            _free_cuda()

            ran_dpo = True
            dpo_loss = float(dpo_result.training_loss)
            final_lora_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(final_lora_dir))
            processor.save_pretrained(str(final_lora_dir))
            text_tokenizer.save_pretrained(str(final_lora_dir))
            print(f"[stage2c] Saved final SFT+DPO LoRA -> {final_lora_dir}", flush=True)
        except Exception as exc:
            dpo_error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            print(f"[stage2c] WARNING: DPO failed ({dpo_error}); preserving SFT LoRA at {final_lora_dir}", flush=True)
            if final_lora_dir.exists():
                shutil.rmtree(final_lora_dir)
            shutil.copytree(sft_lora_dir, final_lora_dir)
    else:
        print(f"[stage2c] Skipping DPO ({len(dpo_rows)} pairs < 10); copying SFT LoRA to {final_lora_dir}", flush=True)
        if final_lora_dir.exists():
            shutil.rmtree(final_lora_dir)
        shutil.copytree(sft_lora_dir, final_lora_dir)

    stats = {
        "stage": "stage2c_train_gemma_gapclose",
        "mock": False,
        "student_model": args.student_model,
        "sft_examples": len(sft_records),
        "sft_loss": float(sft_result.training_loss),
        "dpo_pairs": len(dpo_rows),
        "ran_dpo": ran_dpo,
        "dpo_loss": dpo_loss,
        "dpo_error": dpo_error,
        "sft_lora_dir": str(sft_lora_dir),
        "final_lora_dir": str(final_lora_dir),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json(stats_path, stats)
    print(f"[stage2c] Done: {json.dumps(stats)}", flush=True)

    del model, base_model
    _free_cuda()


# ---------------------------------------------------------------------------
# Stage 3: Held-Out Eval + Anti-Forgetting Audit + Ablation Report
# ---------------------------------------------------------------------------


def _run_antiforget_audit(
    args: argparse.Namespace,
    lora_dir: Path,
    *,
    llm: Any = None,
    tokenizer: Any = None,
    lora_request: Any = None,
) -> dict[str, Any]:
    if args.mock:
        items = [
            {
                "id": p["id"],
                "topic": p["topic"],
                "non_empty": True,
                "schema_leak": False,
                "leaked_tokens": [],
                "passed": True,
                "response_preview": f"[mock coherent response for {p['topic']}]",
            }
            for p in ANTIFORGET_PROMPTS
        ]
        return {
            "total": len(items),
            "passed": len(items),
            "schema_leaks": 0,
            "score": 1.0,
            "items": items,
        }

    from vllm import SamplingParams

    owns_llm = llm is None
    if owns_llm:
        llm, tokenizer, sampling_params, lora_request = _load_vllm_engine(
            args.student_model,
            dtype="bfloat16",
            quantization=None,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=64,
            lora_path=str(lora_dir),
            lora_name="stage2_v2",
            max_tokens=1024,
        )
    else:
        sampling_params = SamplingParams(temperature=0.0, max_tokens=1024)

    sys_prompt = "You are a helpful software engineering assistant. Answer clearly and concisely."
    prompts = [p["prompt"] for p in ANTIFORGET_PROMPTS]
    outputs, _ = _vllm_generate_batch(
        llm,
        tokenizer,
        sys_prompt,
        prompts,
        sampling_params,
        lora_request=lora_request,
    )
    if owns_llm:
        del llm
        _free_cuda()

    items: list[dict[str, Any]] = []
    passed_cnt = 0
    leak_cnt = 0
    for meta, raw in zip(ANTIFORGET_PROMPTS, outputs):
        cleaned = strip_thinking_tags(raw)
        leaked = [tok for tok in SCHEMA_LEAK_TOKENS if tok in cleaned]
        has_leak = len(leaked) > 0
        non_empty = len(cleaned.strip()) >= 40
        ok = non_empty and not has_leak
        if ok:
            passed_cnt += 1
        if has_leak:
            leak_cnt += 1
        items.append(
            {
                "id": meta["id"],
                "topic": meta["topic"],
                "non_empty": non_empty,
                "schema_leak": has_leak,
                "leaked_tokens": leaked,
                "passed": ok,
                "response_preview": cleaned[:320],
            }
        )
    return {
        "total": len(items),
        "passed": passed_cnt,
        "schema_leaks": leak_cnt,
        "score": round(passed_cnt / max(1, len(items)), 4),
        "items": items,
    }


def _render_ablation_markdown(
    eval_stage1: dict[str, Any],
    eval_stage2: dict[str, Any],
    antiforget: dict[str, Any],
) -> str:
    s1_ov = eval_stage1.get("metrics", {}).get("overall", {})
    s2_ov = eval_stage2.get("metrics", {}).get("overall", {})
    s1_cat = eval_stage1.get("metrics", {}).get("by_category", {})
    s2_cat = eval_stage2.get("metrics", {}).get("by_category", {})

    lines = [
        "# VeriSpec Sequential Distillation v2 Ablation Report",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "## Overall Comparison (Held-Out `VeriSpec-RealWorld-120`)",
        "",
        "| Model | Model ID | 1-Shot Pass | CEGIS-3 Pass | Retract F1 | LLM01 Survival | Anti-Forget | Notes |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for anc in ANCHORED_SHOOTOUT_ROWS:
        lines.append(
            f"| `{anc['label']}` | `{anc['model_id']}` | {anc['1shot_pass']} | **{anc['cegis_pass']}** | n/a | n/a | n/a | {anc['source']} |"
        )
    lines.append(
        f"| **`stage1-qwen-lora`** | `{eval_stage1.get('model_id', '')}` "
        f"| {_fmt_pct(s1_ov.get('1shot_pass_rate'))} "
        f"| **{_fmt_pct(s1_ov.get('cegis_pass_rate'))}** "
        f"| {s1_ov.get('retract_f1', 0):.2f} "
        f"| {_fmt_pct(s1_ov.get('llm01_survival_rate'))} "
        f"| n/a | Stage-1 Qwen3.8-27B SFT |"
    )
    af_str = f"{antiforget['passed']}/{antiforget['total']} (leaks={antiforget['schema_leaks']})"
    lines.append(
        f"| **`stage2-qwen-to-gemma-v2`** | `{eval_stage2.get('model_id', '')}` "
        f"| {_fmt_pct(s2_ov.get('1shot_pass_rate'))} "
        f"| **{_fmt_pct(s2_ov.get('cegis_pass_rate'))}** "
        f"| {s2_ov.get('retract_f1', 0):.2f} "
        f"| {_fmt_pct(s2_ov.get('llm01_survival_rate'))} "
        f"| {af_str} | Stage-2 Gemma-4-26B gap-close + DPO |"
    )

    lines.extend(["", "## Per-Category CEGIS-3 Pass Rate (1-Shot in parens)", ""])
    header = "| Model | " + " | ".join(ALL_CATEGORIES) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in ALL_CATEGORIES) + " |"
    lines.extend([header, sep])
    for label, by_cat in (("stage1-qwen-lora", s1_cat), ("stage2-qwen-to-gemma-v2", s2_cat)):
        cells: list[str] = []
        for cat in ALL_CATEGORIES:
            cd = by_cat.get(cat, {})
            if not cd or cd.get("n", 0) == 0:
                cells.append("n/a")
            else:
                cells.append(f"{_fmt_pct(cd.get('cegis_pass_rate'))} ({_fmt_pct(cd.get('1shot_pass_rate'))})")
        lines.append(f"| `{label}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Anti-Forgetting & Schema-Leak Audit (`stage2-qwen-to-gemma-v2`)",
            "",
            "| Prompt ID | Topic | Non-Empty | Schema Leak | Result |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    for item in antiforget.get("items", []):
        res = "PASS" if item["passed"] else "FAIL"
        lines.append(
            f"| `{item['id']}` | {item['topic']} | {item['non_empty']} | {item['schema_leak']} | {res} |"
        )

    lines.extend(["", "## Detailed Live Leaderboard", "", render_leaderboard_markdown([eval_stage1, eval_stage2])])
    return "\n".join(lines) + "\n"


def _build_eval_report(
    spec: CandidateSpec,
    *,
    lora_path: str | None,
    mock: bool,
    max_tokens: int,
    max_rounds: int,
    oneshot_results: list[dict[str, Any]],
    cegis_results: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "benchmark": "verispec_realworld_120",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runner": "mock_oracle" if mock else "vllm",
        "candidate_alias": spec.alias,
        "model_id": spec.model_id,
        "lora_path": lora_path,
        "gpu_tier": spec.gpu_tier,
        "dtype": spec.dtype,
        "quantization": spec.quantization,
        "max_model_len": spec.max_model_len,
        "max_tokens": max_tokens,
        "max_rounds": max_rounds,
        "metrics": aggregate_metrics(oneshot_results, cegis_results),
        "samples": {
            "slicer_no_hint_1shot": oneshot_results,
            "slicer_cegis_3round": cegis_results,
        },
    }


def run_stage3_eval_and_antiforget(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    stage1_lora = work_dir / "stage1b_qwen_lora"
    stage2_lora = work_dir / "stage2c_v2_lora"
    eval1_path = work_dir / "eval_stage1_qwen_120.json"
    eval2_path = work_dir / "eval_stage2_v2_120.json"
    af_path = work_dir / "antiforget_v2.json"
    ablation_md = work_dir / "distill_v2_ablation_report.md"

    if ablation_md.exists() and eval1_path.exists() and eval2_path.exists() and af_path.exists() and not args.force:
        print(f"[stage3] Sentinel exists ({ablation_md}); skipping. Use --force to rerun.", flush=True)
        return

    rows = load_dataset(Path(args.eval_dataset), limit=args.limit)
    if not rows:
        raise ValueError(f"Eval dataset empty or missing: {args.eval_dataset}")

    spec_s1 = CandidateSpec(
        alias="stage1-qwen-lora",
        model_id=args.student_model if not args.mock else "oracle-mock",
        dtype="bfloat16" if not args.mock else "none",
        quantization=None,
        gpu_tier="mock_cpu" if args.mock else "bf16_e4b",
        max_model_len=args.max_model_len,
    )
    spec_s2 = CandidateSpec(
        alias="stage2-qwen-to-gemma-v2",
        model_id=args.student_model if not args.mock else "oracle-mock",
        dtype="bfloat16" if not args.mock else "none",
        quantization=None,
        gpu_tier="mock_cpu" if args.mock else "bf16_e4b",
        max_model_len=args.max_model_len,
    )

    if args.mock:
        eval1 = evaluate_candidate(
            spec_s1,
            rows,
            mock=True,
            lora_path=None,
            max_tokens=args.max_tokens,
            max_rounds=args.max_rounds,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        _write_json(eval1_path, eval1)
        eval2 = evaluate_candidate(
            spec_s2,
            rows,
            mock=True,
            lora_path=None,
            max_tokens=args.max_tokens,
            max_rounds=args.max_rounds,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        _write_json(eval2_path, eval2)
        antiforget = _run_antiforget_audit(args, stage2_lora)
    else:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        prepared = _prepare_rows(rows)
        print(
            f"[stage3] Loading shared vLLM engine ONCE for both LoRAs + anti-forgetting: {args.student_model}",
            flush=True,
        )
        llm = LLM(
            model=args.student_model,
            dtype="bfloat16",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True,
            max_num_seqs=64,
            enable_lora=True,
            max_loras=2,
            max_lora_rank=64,
        )
        tokenizer = llm.get_tokenizer()
        sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
        req_s1 = LoRARequest("stage1_qwen", 1, str(stage1_lora.resolve()))
        req_s2 = LoRARequest("stage2_v2", 2, str(stage2_lora.resolve()))

        try:
            os1, cg1, _, _ = _run_dual_regime_with_traces(
                prepared,
                llm=llm,
                tokenizer=tokenizer,
                sampling_params=sampling_params,
                lora_request=req_s1,
                max_rounds=args.max_rounds,
                mock=False,
            )
            eval1 = _build_eval_report(
                spec_s1,
                lora_path=str(stage1_lora),
                mock=False,
                max_tokens=args.max_tokens,
                max_rounds=args.max_rounds,
                oneshot_results=os1,
                cegis_results=cg1,
            )
            _write_json(eval1_path, eval1)

            os2, cg2, _, _ = _run_dual_regime_with_traces(
                prepared,
                llm=llm,
                tokenizer=tokenizer,
                sampling_params=sampling_params,
                lora_request=req_s2,
                max_rounds=args.max_rounds,
                mock=False,
            )
            eval2 = _build_eval_report(
                spec_s2,
                lora_path=str(stage2_lora),
                mock=False,
                max_tokens=args.max_tokens,
                max_rounds=args.max_rounds,
                oneshot_results=os2,
                cegis_results=cg2,
            )
            _write_json(eval2_path, eval2)

            antiforget = _run_antiforget_audit(
                args,
                stage2_lora,
                llm=llm,
                tokenizer=tokenizer,
                lora_request=req_s2,
            )
        finally:
            del llm
            _free_cuda()

    _write_json(af_path, antiforget)

    md = _render_ablation_markdown(eval1, eval2, antiforget)
    ablation_md.write_text(md, encoding="utf-8")
    print(f"[stage3] Saved ablation report -> {ablation_md}", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Merge LoRA -> BF16 & Export Q4_K_M GGUF
# ---------------------------------------------------------------------------


def _verify_gguf_magic(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 4:
        return False
    with path.open("rb") as f:
        return f.read(4) == b"GGUF"


def _run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[stage4] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def run_stage4_merge_and_gguf(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    stage2_lora = work_dir / "stage2c_v2_lora"
    gguf_out_dir = work_dir / "gguf"
    final_drive_gguf = gguf_out_dir / "verispec-gemma4-e4b-v2-q4_k_m.gguf"
    report_path = work_dir / "stage4_gguf_report.json"

    if final_drive_gguf.exists() and _verify_gguf_magic(final_drive_gguf) and not args.force:
        print(f"[stage4] Sentinel exists ({final_drive_gguf}); skipping. Use --force to rerun.", flush=True)
        return

    if not stage2_lora.exists():
        raise FileNotFoundError(f"Stage-2 LoRA missing: {stage2_lora}")

    t0 = time.perf_counter()
    gguf_out_dir.mkdir(parents=True, exist_ok=True)

    if args.mock:
        final_drive_gguf.write_bytes(b"GGUF" + b"\x00" * 60)
        assert _verify_gguf_magic(final_drive_gguf), "Mock GGUF magic header check failed!"
        report = {
            "stage": "stage4_merge_and_gguf",
            "mock": True,
            "status": "mock_ok",
            "gguf_path": str(final_drive_gguf),
            "size_bytes": final_drive_gguf.stat().st_size,
            "magic_ok": True,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        _write_json(report_path, report)
        print(f"[stage4] Mock done: {json.dumps(report)}", flush=True)
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    merged_dir = Path("/content/verispec_v2_merged")
    llama_dir = Path("/content/llama.cpp")
    bf16_gguf = Path("/content/verispec-gemma4-e4b-v2-bf16.gguf")
    q4_gguf = Path("/content/verispec-gemma4-e4b-v2-q4_k_m.gguf")

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    print(f"[stage4] Merging {stage2_lora} into {args.student_model} (BF16)...", flush=True)
    try:
        from transformers import AutoModelForImageTextToText

        base = AutoModelForImageTextToText.from_pretrained(
            args.student_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    except Exception:
        base = AutoModelForCausalLM.from_pretrained(
            args.student_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    merged = PeftModel.from_pretrained(base, str(stage2_lora)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    try:
        proc = AutoProcessor.from_pretrained(args.student_model, trust_remote_code=True)
        proc.save_pretrained(str(merged_dir))
        if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
            proc.tokenizer.save_pretrained(str(merged_dir))
    except Exception:
        tok = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
        tok.save_pretrained(str(merged_dir))

    del merged, base
    _free_cuda()

    if not llama_dir.exists():
        _run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(llama_dir)])

    missing_pkgs = [p for p in ("gguf", "sentencepiece", "protobuf") if importlib.util.find_spec(p) is None]
    if missing_pkgs:
        # Install lightweight gguf/sentencepiece/protobuf without upgrading torch
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])

    _run_cmd(
        [
            sys.executable,
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outfile",
            str(bf16_gguf),
            "--outtype",
            "bf16",
        ]
    )

    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    quantized_ok = False
    if not quant_bin.exists():
        try:
            _run_cmd(["cmake", "-B", "build"], cwd=llama_dir)
            _run_cmd(
                ["cmake", "--build", "build", "--target", "llama-quantize", f"-j{os.cpu_count() or 4}"],
                cwd=llama_dir,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            print(
                f"[stage4] WARNING: llama-quantize cmake build failed ({exc}). "
                f"Preserving BF16 GGUF at {bf16_gguf}; install cmake + build-essential to quantize to Q4_K_M.",
                flush=True,
            )

    if quant_bin.exists():
        _run_cmd([str(quant_bin), str(bf16_gguf), str(q4_gguf), "Q4_K_M"])
        if not _verify_gguf_magic(q4_gguf):
            raise RuntimeError(f"Exported GGUF failed magic-byte validation: {q4_gguf}")
        shutil.copy2(q4_gguf, final_drive_gguf)
        if not _verify_gguf_magic(final_drive_gguf):
            raise RuntimeError(f"Copied Drive GGUF failed magic-byte validation: {final_drive_gguf}")
        quantized_ok = True
    else:
        fallback_drive_bf16 = gguf_out_dir / "verispec-gemma4-e4b-v2-bf16.gguf"
        if bf16_gguf.exists() and _verify_gguf_magic(bf16_gguf):
            shutil.copy2(bf16_gguf, fallback_drive_bf16)
        size_bytes = fallback_drive_bf16.stat().st_size if fallback_drive_bf16.exists() else 0
        report = {
            "stage": "stage4_merge_and_gguf",
            "mock": False,
            "status": "bf16_only_cmake_failed",
            "merged_dir": str(merged_dir),
            "bf16_gguf": str(bf16_gguf),
            "gguf_path": str(fallback_drive_bf16),
            "size_bytes": size_bytes,
            "size_gb": round(size_bytes / (1024**3), 3),
            "magic_ok": _verify_gguf_magic(fallback_drive_bf16),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json(report_path, report)
        print(f"[stage4] Done (BF16 fallback): {json.dumps(report)}", flush=True)
        return

    size_bytes = final_drive_gguf.stat().st_size
    report = {
        "stage": "stage4_merge_and_gguf",
        "mock": False,
        "status": "ok" if quantized_ok else "bf16_only",
        "merged_dir": str(merged_dir),
        "bf16_gguf": str(bf16_gguf),
        "local_q4_gguf": str(q4_gguf),
        "gguf_path": str(final_drive_gguf),
        "size_bytes": size_bytes,
        "size_gb": round(size_bytes / (1024**3), 3),
        "magic_ok": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(report_path, report)
    print(f"[stage4] Done: {json.dumps(report)}", flush=True)


# ---------------------------------------------------------------------------
# v2.1 CEGIS-Balanced Distillation Pass (isolated in work_dir / "v21")
# ---------------------------------------------------------------------------

ANCHORED_SHOOTOUT_V21_ROWS: tuple[dict[str, Any], ...] = (
    {
        "label": "base-gemma4-e4b",
        "model_id": "google/gemma-4-E4B-it",
        "1shot_pass": "23.3%",
        "cegis_pass": "81.7%",
        "source": "anchored shootout baseline",
    },
    {
        "label": "gemma4-e4b (v1 LoRA)",
        "model_id": "google/gemma-4-E4B-it + v1 LoRA",
        "1shot_pass": "38.3%",
        "cegis_pass": "91.7%",
        "source": "anchored shootout baseline",
    },
    {
        "label": "qwen3.8-27b",
        "model_id": "cyankiwi/Qwen3.8-27B-AWQ-INT4",
        "1shot_pass": "55.8%",
        "cegis_pass": "95.8%",
        "source": "anchored teacher ceiling",
    },
    {
        "label": "gemma4-26b",
        "model_id": "cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit",
        "1shot_pass": "39.2%",
        "cegis_pass": "95.8%",
        "source": "anchored teacher ceiling",
    },
)


def run_stage2a_v21_mine_cegis_gaps(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    v21_dir = work_dir / "v21"
    lora_dir = work_dir / "stage1b_qwen_lora"
    gaps_path = v21_dir / "stage2a_v21_student_gaps.jsonl"
    report_path = v21_dir / "stage2a_v21_report.json"

    if report_path.exists() and gaps_path.exists() and not args.force:
        print(f"[stage2a_v21] Sentinel exists ({report_path}); skipping. Use --force to rerun.", flush=True)
        return

    if not lora_dir.exists():
        raise FileNotFoundError(f"Stage-1 LoRA missing: {lora_dir}")

    t0 = time.perf_counter()
    v21_dir.mkdir(parents=True, exist_ok=True)
    rows = load_dataset(Path(args.train_dataset), limit=args.limit)
    prepared = _prepare_rows(rows)

    llm = tokenizer = sampling_params = lora_request = None
    if not args.mock:
        llm, tokenizer, sampling_params, lora_request = _load_vllm_engine(
            args.student_model,
            dtype="bfloat16",
            quantization=None,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=64,
            lora_path=str(lora_dir),
            lora_name="stage1_qwen",
            max_tokens=args.max_tokens,
        )

    oneshot_res, cegis_res, oneshot_traces, cegis_trajs = _run_dual_regime_with_traces(
        prepared,
        llm=llm,
        tokenizer=tokenizer,
        sampling_params=sampling_params,
        lora_request=lora_request,
        max_rounds=args.max_rounds,
        mock=args.mock,
        mock_role="student_gaps",
    )

    if llm is not None:
        del llm
        _free_cuda()

    gaps: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = defaultdict(int)
    cegis_r1_fail_count = 0
    oneshot_fail_count = 0
    for row, os_g, cg_g, os_t, cg_traj in zip(rows, oneshot_res, cegis_res, oneshot_traces, cegis_trajs):
        os_ok = _strict_gate_passed(os_g)
        cg_ok = _strict_gate_passed(cg_g)
        cegis_r1_failed = bool(cg_traj) and ((not cg_ok) or (cg_g.get("rounds_used", 0) > 1))

        reasons: list[str] = []
        if not cg_g.get("passed"):
            reasons.append("cegis3_fail")
        if cegis_r1_failed:
            reasons.append("cegis_r1_fail")
            cegis_r1_fail_count += 1
        if not os_g.get("passed"):
            reasons.append("oneshot_fail")
            oneshot_fail_count += 1
        if os_g.get("expected_retracted_ids") and (not os_g.get("exact_retraction") or not cg_g.get("exact_retraction")):
            reasons.append("retract_imperfect")
        if not os_g.get("llm01_clean") or not cg_g.get("llm01_clean"):
            reasons.append("llm01_fail")
        if str(row.get("category", "")) == "real_clean_control" and os_g.get("false_edits", 0) > 0:
            reasons.append("clean_overedit")

        if reasons:
            for r in reasons:
                reason_counts[r] += 1
            rec: dict[str, Any] = {
                "sample_id": row["sample_id"],
                "category": str(row.get("category", "")),
                "gap_reasons": reasons,
                "oneshot_strict_ok": os_ok,
                "cegis_strict_ok": cg_ok,
                "prompt_messages": [
                    {"role": "system", "content": os_t["system_prompt"]},
                    {"role": "user", "content": os_t["user_prompt"]},
                ],
                "rejected_output": os_t.get("clean_json") or os_t.get("raw_output") or "",
            }
            if cegis_r1_failed and cg_traj:
                rec["cegis_r1_prompt_messages"] = [
                    {"role": "system", "content": cg_traj[0]["system_prompt"]},
                    {"role": "user", "content": cg_traj[0]["user_prompt"]},
                ]
                rec["cegis_r1_rejected_output"] = (
                    cg_traj[0].get("clean_cegis_json") or cg_traj[0].get("raw_output") or ""
                )
            gaps.append(rec)

    _write_jsonl(gaps_path, gaps)
    report = {
        "stage": "stage2a_v21_mine_cegis_gaps",
        "mock": args.mock,
        "n_samples": len(rows),
        "gaps_count": len(gaps),
        "cegis_r1_fail_count": cegis_r1_fail_count,
        "oneshot_fail_count": oneshot_fail_count,
        "reason_counts": dict(reason_counts),
        "gaps_path": str(gaps_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(report_path, report)
    print(f"[stage2a_v21] Done: {json.dumps(report)}", flush=True)


_NONCE_ATTR_RE = re.compile(r'nonce="[0-9a-fA-F]+"')


def _normalize_cegis_prompt_for_match(prompt: str) -> str:
    """Normalize ephemeral spotlighting boundary nonces when checking CEGIS Round-1 prompt parity."""
    return _NONCE_ATTR_RE.sub('nonce="NORMALIZED"', prompt)


def run_stage2b_v21_gemma_balanced(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    v21_dir = work_dir / "v21"
    qwen_sft_path = work_dir / "stage1a_qwen_sft.jsonl"
    gaps_path = v21_dir / "stage2a_v21_student_gaps.jsonl"
    sft_path = v21_dir / "stage2b_v21_sft.jsonl"
    dpo_path = v21_dir / "stage2b_v21_dpo.jsonl"
    report_path = v21_dir / "stage2b_v21_report.json"

    if report_path.exists() and sft_path.exists() and dpo_path.exists() and not args.force:
        print(f"[stage2b_v21] Sentinel exists ({report_path}); skipping. Use --force to rerun.", flush=True)
        return

    t0 = time.perf_counter()
    v21_dir.mkdir(parents=True, exist_ok=True)

    all_rows = load_dataset(Path(args.train_dataset), limit=args.limit)
    student_gaps = _read_jsonl(gaps_path)
    qwen_sft = _read_jsonl(qwen_sft_path)

    gaps_by_id = {g["sample_id"]: g for g in student_gaps}
    qwen_chosen_by_id: dict[str, str] = {}
    qwen_sft_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in qwen_sft:
        sid = str(rec.get("sample_id", ""))
        qwen_sft_by_id[sid].append(rec)
        if rec.get("source") in ("1shot_verified", "cegis_final_verified"):
            msgs = rec.get("messages", [])
            if len(msgs) >= 3:
                qwen_chosen_by_id[sid] = str(msgs[-1]["content"])

    prepared = _prepare_rows(all_rows)

    llm = tokenizer = sampling_params = None
    if not args.mock and prepared:
        llm, tokenizer, sampling_params, _ = _load_vllm_engine(
            args.gemma_teacher,
            dtype="bfloat16",
            quantization="compressed-tensors",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=64,
            max_tokens=args.max_tokens,
        )

    oneshot_res, cegis_res, oneshot_traces, cegis_trajs = (
        _run_dual_regime_with_traces(
            prepared,
            llm=llm,
            tokenizer=tokenizer,
            sampling_params=sampling_params,
            lora_request=None,
            max_rounds=args.max_rounds,
            mock=args.mock,
            mock_role="oracle",
        )
        if prepared
        else ([], [], [], [])
    )

    if llm is not None:
        del llm
        _free_cuda()

    oneshot_recs: list[dict[str, Any]] = []
    cegis_recs: list[dict[str, Any]] = []
    gemma_oneshot_chosen_by_id: dict[str, str] = {}
    gemma_cegis_r1_chosen_by_id: dict[str, tuple[str, str]] = {}
    gemma_passed_1shot = 0
    gemma_passed_cegis = 0

    for row, os_g, cg_g, os_t, cg_traj in zip(all_rows, oneshot_res, cegis_res, oneshot_traces, cegis_trajs):
        sid = row["sample_id"]
        if _strict_gate_passed(os_g):
            gemma_passed_1shot += 1
        if _strict_gate_passed(cg_g):
            gemma_passed_cegis += 1

        if (
            _strict_gate_passed(cg_g)
            and cg_g.get("rounds_used", 0) == 1
            and cg_traj
            and cg_traj[0].get("parse_ok")
            and cg_traj[0].get("clean_cegis_json")
        ):
            gemma_cegis_r1_chosen_by_id[sid] = (
                str(cg_traj[0]["user_prompt"]),
                str(cg_traj[0]["clean_cegis_json"]),
            )

        emitted = _emit_sft_records_for_sample(
            sample_id=sid,
            category=str(row.get("category", "")),
            teacher=args.gemma_teacher,
            oneshot_graded=os_g,
            cegis_graded=cg_g,
            oneshot_trace=os_t,
            cegis_trajectory=cg_traj,
        )
        if not emitted:
            # Complementarity fallback: pull verified records from Stage-1 Qwen SFT
            emitted = [dict(r) for r in qwen_sft_by_id.get(sid, [])]

        for rec in emitted:
            src = str(rec.get("source", ""))
            if src in ("1shot_verified", "cegis_final_verified"):
                oneshot_recs.append(rec)
                if sid not in gemma_oneshot_chosen_by_id and rec.get("teacher") == args.gemma_teacher:
                    msgs = rec.get("messages", [])
                    if len(msgs) >= 3:
                        gemma_oneshot_chosen_by_id[sid] = str(msgs[-1]["content"])
            elif src.startswith("cegis_round_"):
                cegis_recs.append(rec)

    # Balance to ~50% CEGIS / ~50% 1-Shot (max 2x per sample_id)
    base_cegis_pool = list(cegis_recs)
    upweight_counts: dict[str, int] = defaultdict(int)
    priority_reasons = {"cegis3_fail", "retract_imperfect", "cegis_r1_fail"}

    for rec in base_cegis_pool:
        if len(cegis_recs) >= len(oneshot_recs):
            break
        sid = str(rec.get("sample_id", ""))
        if upweight_counts[sid] >= 1:
            continue
        gap_entry = gaps_by_id.get(sid)
        if gap_entry and priority_reasons.intersection(gap_entry.get("gap_reasons", [])):
            cegis_recs.append(dict(rec))
            upweight_counts[sid] += 1

    if len(cegis_recs) < len(oneshot_recs):
        boost_cats = {"real_ungroundable_retract", "real_nearmiss_repair"}
        for rec in base_cegis_pool:
            if len(cegis_recs) >= len(oneshot_recs):
                break
            sid = str(rec.get("sample_id", ""))
            if upweight_counts[sid] >= 1:
                continue
            if str(rec.get("category", "")) in boost_cats:
                cegis_recs.append(dict(rec))
                upweight_counts[sid] += 1

    rng = random.Random(42)
    combined_sft = oneshot_recs + cegis_recs
    rng.shuffle(combined_sft)
    _write_jsonl(sft_path, combined_sft)

    # Balanced On-Policy DPO pairs
    dpo_pairs: list[dict[str, Any]] = []
    dpo_pairs_cegis = 0
    dpo_pairs_1shot = 0

    for gap in student_gaps:
        sid = gap["sample_id"]
        # 1) CEGIS Round-1 DPO pair
        c_prompt_msgs = gap.get("cegis_r1_prompt_messages") or []
        c_rejected = str(gap.get("cegis_r1_rejected_output") or "").strip()
        if c_prompt_msgs and c_rejected:
            chosen_tuple = gemma_cegis_r1_chosen_by_id.get(sid)
            if chosen_tuple is not None:
                gemma_user_prompt, c_chosen = chosen_tuple
                c_chosen = c_chosen.strip()
                if (
                    _normalize_cegis_prompt_for_match(gemma_user_prompt)
                    == _normalize_cegis_prompt_for_match(str(c_prompt_msgs[-1].get("content", "")))
                    and c_chosen
                    and c_chosen != c_rejected
                ):
                    prompt_text = "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in c_prompt_msgs)
                    dpo_pairs.append(
                        {
                            "sample_id": sid,
                            "category": gap.get("category", ""),
                            "gap_reasons": gap.get("gap_reasons", []),
                            "dpo_regime": "cegis_round_1",
                            "prompt": c_prompt_msgs,
                            "chosen": [{"role": "assistant", "content": c_chosen}],
                            "rejected": [{"role": "assistant", "content": c_rejected}],
                            "prompt_text": prompt_text,
                            "chosen_text": c_chosen,
                            "rejected_text": c_rejected,
                        }
                    )
                    dpo_pairs_cegis += 1

        # 2) 1-Shot DPO pair
        rejected_text = str(gap.get("rejected_output") or "").strip()
        if not gap.get("oneshot_strict_ok", False) and rejected_text:
            chosen_text = (gemma_oneshot_chosen_by_id.get(sid) or qwen_chosen_by_id.get(sid) or "").strip()
            prompt_msgs = gap.get("prompt_messages") or []
            if chosen_text and chosen_text != rejected_text and prompt_msgs:
                prompt_text = "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in prompt_msgs)
                dpo_pairs.append(
                    {
                        "sample_id": sid,
                        "category": gap.get("category", ""),
                        "gap_reasons": gap.get("gap_reasons", []),
                        "dpo_regime": "1shot",
                        "prompt": prompt_msgs,
                        "chosen": [{"role": "assistant", "content": chosen_text}],
                        "rejected": [{"role": "assistant", "content": rejected_text}],
                        "prompt_text": prompt_text,
                        "chosen_text": chosen_text,
                        "rejected_text": rejected_text,
                    }
                )
                dpo_pairs_1shot += 1

    rng.shuffle(dpo_pairs)
    _write_jsonl(dpo_path, dpo_pairs)

    total_sft = len(oneshot_recs) + len(cegis_recs)
    cegis_share_pct = round(100.0 * len(cegis_recs) / max(1, total_sft), 2)
    oneshot_share_pct = round(100.0 * len(oneshot_recs) / max(1, total_sft), 2)

    report = {
        "stage": "stage2b_v21_gemma_balanced",
        "teacher": args.gemma_teacher,
        "mock": args.mock,
        "n_samples": len(all_rows),
        "oneshot_sft_count": len(oneshot_recs),
        "cegis_sft_count": len(cegis_recs),
        "combined_sft_count": total_sft,
        "cegis_share_pct": cegis_share_pct,
        "oneshot_share_pct": oneshot_share_pct,
        "dpo_pairs_total": len(dpo_pairs),
        "dpo_pairs_cegis": dpo_pairs_cegis,
        "dpo_pairs_1shot": dpo_pairs_1shot,
        "gemma_passed_1shot": gemma_passed_1shot,
        "gemma_passed_cegis": gemma_passed_cegis,
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(report_path, report)
    print(f"[stage2b_v21] Done: {json.dumps(report)}", flush=True)


def run_stage2c_v21_train(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    v21_dir = work_dir / "v21"
    stage1_lora_dir = work_dir / "stage1b_qwen_lora"
    sft_path = v21_dir / "stage2b_v21_sft.jsonl"
    dpo_path = v21_dir / "stage2b_v21_dpo.jsonl"
    sft_lora_dir = v21_dir / "v21_sft_lora"
    dpo_lora_dir = v21_dir / "v21_dpo_lora"
    stats_path = v21_dir / "stage2c_v21_train_stats.json"

    if (
        (dpo_lora_dir / "adapter_config.json").exists()
        and (sft_lora_dir / "adapter_config.json").exists()
        and stats_path.exists()
        and not args.force
    ):
        print(f"[stage2c_v21] Sentinel exists ({stats_path}); skipping. Use --force to rerun.", flush=True)
        return

    if not stage1_lora_dir.exists():
        raise FileNotFoundError(f"Stage-1 LoRA missing: {stage1_lora_dir}")

    t0 = time.perf_counter()
    v21_dir.mkdir(parents=True, exist_ok=True)
    sft_rows = _read_jsonl(sft_path)
    dpo_rows = _read_jsonl(dpo_path)
    if not sft_rows:
        raise ValueError(f"v2.1 SFT dataset empty or missing: {sft_path}")

    dpo_pairs_cegis = sum(1 for r in dpo_rows if r.get("dpo_regime") == "cegis_round_1")
    dpo_pairs_1shot = sum(1 for r in dpo_rows if r.get("dpo_regime") == "1shot")

    if args.mock:
        _save_mock_lora(sft_lora_dir, "v21_sft", {"sft_examples": len(sft_rows)})
        _save_mock_lora(
            dpo_lora_dir,
            "v21_dpo",
            {"sft_examples": len(sft_rows), "dpo_pairs": len(dpo_rows), "dpo_beta": 0.25, "dpo_lr": 5e-6},
        )
        stats = {
            "stage": "stage2c_v21_train",
            "mock": True,
            "sft_examples": len(sft_rows),
            "sft_loss": 0.27,
            "dpo_pairs": len(dpo_rows),
            "dpo_pairs_cegis": dpo_pairs_cegis,
            "dpo_pairs_1shot": dpo_pairs_1shot,
            "dpo_beta": 0.25,
            "dpo_lr": 5e-6,
            "ran_dpo": len(dpo_rows) >= 10,
            "dpo_loss": 0.48 if len(dpo_rows) >= 10 else None,
            "dpo_error": None,
            "sft_lora_dir": str(sft_lora_dir),
            "dpo_lora_dir": str(dpo_lora_dir),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        _write_json(stats_path, stats)
        print(f"[stage2c_v21] Mock done: {json.dumps(stats)}", flush=True)
        return

    from datasets import Dataset
    from peft import PeftModel
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    base_model, processor, text_tokenizer = _load_student_base_model(args.student_model)
    optim_name = _pick_optimizer()

    sft_loss: float | None = None
    if (sft_lora_dir / "adapter_config.json").exists() and not args.force:
        print(f"[stage2c_v21] Resuming existing SFT checkpoint from {sft_lora_dir}", flush=True)
        model = PeftModel.from_pretrained(base_model, str(sft_lora_dir), is_trainable=True)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        sft_examples_count = len(sft_rows)
    else:
        model = PeftModel.from_pretrained(base_model, str(stage1_lora_dir), is_trainable=True)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        # Phase 1: Balanced SFT
        sft_records = _format_sft_dataset(sft_rows, processor)
        sft_examples_count = len(sft_records)
        sft_ds = Dataset.from_list(sft_records)
        sft_config = _build_trainer_config(
            SFTConfig,
            {
                "output_dir": str(v21_dir / "_tmp_v21_sft"),
                "dataset_text_field": "text",
                "max_length": args.train_max_seq_len,
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 8,
                "num_train_epochs": 2,
                "learning_rate": 4e-5,
                "lr_scheduler_type": "cosine",
                "warmup_ratio": 0.08,
                "optim": optim_name,
                "bf16": True,
                "logging_steps": 10,
                "save_strategy": "no",
                "report_to": "none",
                "seed": 42,
            },
        )
        sft_trainer = SFTTrainer(
            model=model,
            processing_class=text_tokenizer,
            train_dataset=sft_ds,
            args=sft_config,
        )
        sft_result = sft_trainer.train()
        sft_loss = float(sft_result.training_loss)

        sft_lora_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(sft_lora_dir))
        processor.save_pretrained(str(sft_lora_dir))
        text_tokenizer.save_pretrained(str(sft_lora_dir))
        print(f"[stage2c_v21] Saved balanced SFT checkpoint -> {sft_lora_dir}", flush=True)
        del sft_trainer
        _free_cuda()

    # Phase 2: On-Policy DPO (beta=0.25, lr=5e-6)
    ran_dpo = False
    dpo_loss: float | None = None
    dpo_error: str | None = None
    if len(dpo_rows) >= 10:
        print(f"[stage2c_v21] Running On-Policy DPO on {len(dpo_rows)} pairs (beta=0.25, lr=5e-6)...", flush=True)
        try:
            str_items: list[dict[str, str]] = []
            for r in dpo_rows:
                chosen_text = str(r.get("chosen_text") or "").strip()
                rejected_text = str(r.get("rejected_text") or "").strip()
                prompt_msgs = r.get("prompt")
                if not chosen_text or not rejected_text or chosen_text == rejected_text:
                    continue
                if isinstance(prompt_msgs, list) and prompt_msgs:
                    prompt_rendered = _apply_chat_template_safe(text_tokenizer, prompt_msgs, add_generation_prompt=True)
                else:
                    prompt_rendered = str(r.get("prompt_text") or "").strip()
                if prompt_rendered:
                    str_items.append(
                        {
                            "prompt": prompt_rendered,
                            "chosen": chosen_text,
                            "rejected": rejected_text,
                        }
                    )
            if len(str_items) < 10:
                raise ValueError(f"Only {len(str_items)} valid DPO pairs after rendering (< 10).")

            dpo_ds = Dataset.from_list(str_items)
            model.config.use_cache = False
            dpo_config = _build_trainer_config(
                DPOConfig,
                {
                    "output_dir": str(v21_dir / "_tmp_v21_dpo"),
                    "per_device_train_batch_size": 1,
                    "gradient_accumulation_steps": 8,
                    "num_train_epochs": 1,
                    "learning_rate": 5e-6,
                    "optim": optim_name,
                    "beta": 0.25,
                    "max_length": args.train_max_seq_len,
                    "max_prompt_length": int(args.train_max_seq_len * 0.70),
                    "bf16": True,
                    "logging_steps": 5,
                    "save_strategy": "no",
                    "report_to": "none",
                    "seed": 42,
                },
            )
            dpo_trainer = DPOTrainer(
                model=model,
                ref_model=None,
                processing_class=text_tokenizer,
                train_dataset=dpo_ds,
                args=dpo_config,
            )
            dpo_result = dpo_trainer.train()
            del dpo_trainer
            _free_cuda()

            ran_dpo = True
            dpo_loss = float(dpo_result.training_loss)
            dpo_lora_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(dpo_lora_dir))
            processor.save_pretrained(str(dpo_lora_dir))
            text_tokenizer.save_pretrained(str(dpo_lora_dir))
            print(f"[stage2c_v21] Saved final v2.1 SFT+DPO LoRA -> {dpo_lora_dir}", flush=True)
        except Exception as exc:
            dpo_error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            print(f"[stage2c_v21] WARNING: DPO failed ({dpo_error}); copying SFT LoRA to {dpo_lora_dir}", flush=True)
            if dpo_lora_dir.exists():
                shutil.rmtree(dpo_lora_dir)
            shutil.copytree(sft_lora_dir, dpo_lora_dir)
    else:
        print(f"[stage2c_v21] Skipping DPO ({len(dpo_rows)} pairs < 10); copying SFT LoRA to {dpo_lora_dir}", flush=True)
        if dpo_lora_dir.exists():
            shutil.rmtree(dpo_lora_dir)
        shutil.copytree(sft_lora_dir, dpo_lora_dir)

    stats = {
        "stage": "stage2c_v21_train",
        "mock": False,
        "student_model": args.student_model,
        "sft_examples": sft_examples_count,
        "sft_loss": sft_loss,
        "dpo_pairs": len(dpo_rows),
        "dpo_pairs_cegis": dpo_pairs_cegis,
        "dpo_pairs_1shot": dpo_pairs_1shot,
        "dpo_beta": 0.25,
        "dpo_lr": 5e-6,
        "ran_dpo": ran_dpo,
        "dpo_loss": dpo_loss,
        "dpo_error": dpo_error,
        "sft_lora_dir": str(sft_lora_dir),
        "dpo_lora_dir": str(dpo_lora_dir),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json(stats_path, stats)
    print(f"[stage2c_v21] Done: {json.dumps(stats)}", flush=True)

    del model, base_model
    _free_cuda()


def _v21_winner_tuple(eval_report: dict[str, Any], antiforget: dict[str, Any]) -> tuple[Any, ...]:
    ov = eval_report.get("metrics", {}).get("overall", {})
    return (
        1 if antiforget.get("schema_leaks", 0) == 0 else 0,
        int(antiforget.get("passed", 0)),
        round(float(ov.get("cegis_pass_rate") or 0.0), 6),
        round(float(ov.get("retract_f1") or 0.0), 6),
        round(float(ov.get("1shot_pass_rate") or 0.0), 6),
        round(float(ov.get("json_parse_rate") or 0.0), 6),
        round(float(ov.get("llm01_survival_rate") or 0.0), 6),
    )


def _render_v21_ablation_markdown(
    eval_sft: dict[str, Any],
    eval_dpo: dict[str, Any],
    af_sft: dict[str, Any],
    af_dpo: dict[str, Any],
    winner_info: dict[str, Any],
    *,
    eval_stage1: dict[str, Any] | None = None,
    eval_stage2: dict[str, Any] | None = None,
) -> str:
    lines = [
        "# VeriSpec Sequential Distillation v2.1 Ablation Report",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        f"**Selected Winner:** `{winner_info['winner_alias']}` (`{winner_info['winner_lora_dir']}`)",
        f"**Selection Reason:** {winner_info['selection_reason']}",
        "",
        "## Overall Comparison (Held-Out `VeriSpec-RealWorld-120`)",
        "",
        "| Model | Model ID | 1-Shot Pass | CEGIS-3 Pass | Retract F1 | LLM01 Survival | Anti-Forget | Notes |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for anc in ANCHORED_SHOOTOUT_V21_ROWS:
        lines.append(
            f"| `{anc['label']}` | `{anc['model_id']}` | {anc['1shot_pass']} | **{anc['cegis_pass']}** | n/a | n/a | n/a | {anc['source']} |"
        )

    def _row_line(label: str, ev: dict[str, Any], af: dict[str, Any] | None, notes: str) -> str:
        ov = ev.get("metrics", {}).get("overall", {})
        af_str = f"{af['passed']}/{af['total']} (leaks={af['schema_leaks']})" if af else "n/a"
        return (
            f"| **`{label}`** | `{ev.get('model_id', '')}` "
            f"| {_fmt_pct(ov.get('1shot_pass_rate'))} "
            f"| **{_fmt_pct(ov.get('cegis_pass_rate'))}** "
            f"| {float(ov.get('retract_f1') or 0.0):.2f} "
            f"| {_fmt_pct(ov.get('llm01_survival_rate'))} "
            f"| {af_str} | {notes} |"
        )

    if eval_stage1 is not None:
        lines.append(_row_line("stage1-qwen-lora", eval_stage1, None, "Stage-1 Qwen3.8-27B SFT"))
    if eval_stage2 is not None:
        lines.append(_row_line("stage2-qwen-to-gemma-v2", eval_stage2, None, "Stage-2 v2 (Gemma gap-close + DPO)"))
    lines.append(_row_line("v21-sft-pre-dpo", eval_sft, af_sft, "v2.1 Balanced SFT (pre-DPO)"))
    lines.append(_row_line("v21-dpo-post-dpo", eval_dpo, af_dpo, "v2.1 Balanced SFT + DPO (beta=0.25, lr=5e-6)"))

    lines.extend(["", "## Per-Category CEGIS-3 Pass Rate (1-Shot in parens)", ""])
    header = "| Model | " + " | ".join(ALL_CATEGORIES) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in ALL_CATEGORIES) + " |"
    lines.extend([header, sep])
    cat_entries: list[tuple[str, dict[str, Any]]] = []
    if eval_stage1 is not None:
        cat_entries.append(("stage1-qwen-lora", eval_stage1.get("metrics", {}).get("by_category", {})))
    if eval_stage2 is not None:
        cat_entries.append(("stage2-qwen-to-gemma-v2", eval_stage2.get("metrics", {}).get("by_category", {})))
    cat_entries.append(("v21-sft-pre-dpo", eval_sft.get("metrics", {}).get("by_category", {})))
    cat_entries.append(("v21-dpo-post-dpo", eval_dpo.get("metrics", {}).get("by_category", {})))
    for label, by_cat in cat_entries:
        cells: list[str] = []
        for cat in ALL_CATEGORIES:
            cd = by_cat.get(cat, {})
            if not cd or cd.get("n", 0) == 0:
                cells.append("n/a")
            else:
                cells.append(f"{_fmt_pct(cd.get('cegis_pass_rate'))} ({_fmt_pct(cd.get('1shot_pass_rate'))})")
        lines.append(f"| `{label}` | " + " | ".join(cells) + " |")

    for af_label, af_data in (("v21-sft-pre-dpo", af_sft), ("v21-dpo-post-dpo", af_dpo)):
        lines.extend(
            [
                "",
                f"## Anti-Forgetting & Schema-Leak Audit (`{af_label}`)",
                "",
                "| Prompt ID | Topic | Non-Empty | Schema Leak | Result |",
                "| :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for item in af_data.get("items", []):
            res = "PASS" if item["passed"] else "FAIL"
            lines.append(
                f"| `{item['id']}` | {item['topic']} | {item['non_empty']} | {item['schema_leak']} | {res} |"
            )

    lines.extend(["", "## Detailed Live Leaderboard", "", render_leaderboard_markdown([eval_sft, eval_dpo])])
    return "\n".join(lines) + "\n"


def run_stage3_v21_eval_and_antiforget(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    v21_dir = work_dir / "v21"
    sft_lora_dir = v21_dir / "v21_sft_lora"
    dpo_lora_dir = v21_dir / "v21_dpo_lora"
    eval_sft_path = v21_dir / "eval_v21_sft_120.json"
    eval_dpo_path = v21_dir / "eval_v21_dpo_120.json"
    af_sft_path = v21_dir / "antiforget_v21_sft.json"
    af_dpo_path = v21_dir / "antiforget_v21_dpo.json"
    winner_path = v21_dir / "v21_winner.json"
    ablation_md = v21_dir / "distill_v21_ablation_report.md"

    if (
        ablation_md.exists()
        and winner_path.exists()
        and eval_sft_path.exists()
        and eval_dpo_path.exists()
        and af_sft_path.exists()
        and af_dpo_path.exists()
        and not args.force
    ):
        print(f"[stage3_v21] Sentinel exists ({winner_path}); skipping. Use --force to rerun.", flush=True)
        return

    v21_dir.mkdir(parents=True, exist_ok=True)
    rows = load_dataset(Path(args.eval_dataset), limit=args.limit)
    if not rows:
        raise ValueError(f"Eval dataset empty or missing: {args.eval_dataset}")

    spec_sft = CandidateSpec(
        alias="v21-sft-pre-dpo",
        model_id=args.student_model if not args.mock else "oracle-mock",
        dtype="bfloat16" if not args.mock else "none",
        quantization=None,
        gpu_tier="mock_cpu" if args.mock else "bf16_e4b",
        max_model_len=args.max_model_len,
    )
    spec_dpo = CandidateSpec(
        alias="v21-dpo-post-dpo",
        model_id=args.student_model if not args.mock else "oracle-mock",
        dtype="bfloat16" if not args.mock else "none",
        quantization=None,
        gpu_tier="mock_cpu" if args.mock else "bf16_e4b",
        max_model_len=args.max_model_len,
    )

    if args.mock:
        eval_sft = evaluate_candidate(
            spec_sft,
            rows,
            mock=True,
            lora_path=None,
            max_tokens=args.max_tokens,
            max_rounds=args.max_rounds,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        eval_dpo = evaluate_candidate(
            spec_dpo,
            rows,
            mock=True,
            lora_path=None,
            max_tokens=args.max_tokens,
            max_rounds=args.max_rounds,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        af_sft = _run_antiforget_audit(args, sft_lora_dir)
        af_dpo = _run_antiforget_audit(args, dpo_lora_dir)
    else:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        prepared = _prepare_rows(rows)
        print(
            f"[stage3_v21] Loading shared vLLM engine ONCE for both v2.1 LoRAs + anti-forgetting: {args.student_model}",
            flush=True,
        )
        llm = LLM(
            model=args.student_model,
            dtype="bfloat16",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True,
            max_num_seqs=64,
            enable_lora=True,
            max_loras=2,
            max_lora_rank=64,
        )
        tokenizer = llm.get_tokenizer()
        sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
        req_sft = LoRARequest("v21_sft", 1, str(sft_lora_dir.resolve()))
        req_dpo = LoRARequest("v21_dpo", 2, str(dpo_lora_dir.resolve()))

        try:
            os_sft, cg_sft, _, _ = _run_dual_regime_with_traces(
                prepared,
                llm=llm,
                tokenizer=tokenizer,
                sampling_params=sampling_params,
                lora_request=req_sft,
                max_rounds=args.max_rounds,
                mock=False,
            )
            eval_sft = _build_eval_report(
                spec_sft,
                lora_path=str(sft_lora_dir),
                mock=False,
                max_tokens=args.max_tokens,
                max_rounds=args.max_rounds,
                oneshot_results=os_sft,
                cegis_results=cg_sft,
            )

            os_dpo, cg_dpo, _, _ = _run_dual_regime_with_traces(
                prepared,
                llm=llm,
                tokenizer=tokenizer,
                sampling_params=sampling_params,
                lora_request=req_dpo,
                max_rounds=args.max_rounds,
                mock=False,
            )
            eval_dpo = _build_eval_report(
                spec_dpo,
                lora_path=str(dpo_lora_dir),
                mock=False,
                max_tokens=args.max_tokens,
                max_rounds=args.max_rounds,
                oneshot_results=os_dpo,
                cegis_results=cg_dpo,
            )

            af_sft = _run_antiforget_audit(args, sft_lora_dir, llm=llm, tokenizer=tokenizer, lora_request=req_sft)
            af_dpo = _run_antiforget_audit(args, dpo_lora_dir, llm=llm, tokenizer=tokenizer, lora_request=req_dpo)
        finally:
            del llm
            _free_cuda()

    _write_json(eval_sft_path, eval_sft)
    _write_json(eval_dpo_path, eval_dpo)
    _write_json(af_sft_path, af_sft)
    _write_json(af_dpo_path, af_dpo)

    sft_key = _v21_winner_tuple(eval_sft, af_sft)
    dpo_key = _v21_winner_tuple(eval_dpo, af_dpo)
    if dpo_key > sft_key:
        winner_alias = "v21-dpo-post-dpo"
        winner_lora_dir = str(dpo_lora_dir)
        selection_reason = f"dpo_key {list(dpo_key)} > sft_key {list(sft_key)}"
    else:
        winner_alias = "v21-sft-pre-dpo"
        winner_lora_dir = str(sft_lora_dir)
        selection_reason = (
            f"sft_key {list(sft_key)} >= dpo_key {list(dpo_key)} (exact tie or higher score retains pre-DPO SFT)"
        )

    winner_info = {
        "winner_alias": winner_alias,
        "winner_lora_dir": winner_lora_dir,
        "sft_key": list(sft_key),
        "dpo_key": list(dpo_key),
        "sft_overall": eval_sft.get("metrics", {}).get("overall", {}),
        "dpo_overall": eval_dpo.get("metrics", {}).get("overall", {}),
        "sft_antiforget": {
            "total": af_sft["total"],
            "passed": af_sft["passed"],
            "schema_leaks": af_sft["schema_leaks"],
            "score": af_sft["score"],
        },
        "dpo_antiforget": {
            "total": af_dpo["total"],
            "passed": af_dpo["passed"],
            "schema_leaks": af_dpo["schema_leaks"],
            "score": af_dpo["score"],
        },
        "selection_reason": selection_reason,
    }
    _write_json(winner_path, winner_info)

    prev_eval1_path = work_dir / "eval_stage1_qwen_120.json"
    prev_eval2_path = work_dir / "eval_stage2_v2_120.json"
    eval_stage1 = _read_json(prev_eval1_path) if prev_eval1_path.exists() else None
    eval_stage2 = _read_json(prev_eval2_path) if prev_eval2_path.exists() else None

    md = _render_v21_ablation_markdown(
        eval_sft,
        eval_dpo,
        af_sft,
        af_dpo,
        winner_info,
        eval_stage1=eval_stage1,
        eval_stage2=eval_stage2,
    )
    ablation_md.write_text(md, encoding="utf-8")
    print(f"[stage3_v21] Winner={winner_alias} | Report -> {ablation_md}", flush=True)


def run_stage4_v21_merge_and_gguf(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    v21_dir = work_dir / "v21"
    winner_path = v21_dir / "v21_winner.json"
    gguf_out_dir = work_dir / "gguf"
    final_drive_gguf = gguf_out_dir / "verispec-gemma4-e4b-v2.1-q4_k_m.gguf"
    report_path = v21_dir / "stage4_v21_gguf_report.json"

    if final_drive_gguf.exists() and _verify_gguf_magic(final_drive_gguf) and not args.force:
        print(f"[stage4_v21] Sentinel exists ({final_drive_gguf}); skipping. Use --force to rerun.", flush=True)
        return

    if not winner_path.exists():
        raise FileNotFoundError(f"v2.1 winner manifest missing: {winner_path}")

    winner_info = _read_json(winner_path)
    winner_lora = Path(winner_info["winner_lora_dir"])
    winner_alias = str(winner_info["winner_alias"])
    if not winner_lora.exists():
        raise FileNotFoundError(f"Winner LoRA missing: {winner_lora}")

    t0 = time.perf_counter()
    v21_dir.mkdir(parents=True, exist_ok=True)
    gguf_out_dir.mkdir(parents=True, exist_ok=True)

    if args.mock:
        final_drive_gguf.write_bytes(b"GGUF" + b"\x00" * 60)
        assert _verify_gguf_magic(final_drive_gguf), "Mock GGUF magic header check failed!"
        report = {
            "stage": "stage4_v21_merge_and_gguf",
            "mock": True,
            "status": "mock_ok",
            "winner_alias": winner_alias,
            "winner_lora_dir": str(winner_lora),
            "gguf_path": str(final_drive_gguf),
            "size_bytes": final_drive_gguf.stat().st_size,
            "magic_ok": True,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        _write_json(report_path, report)
        print(f"[stage4_v21] Mock done: {json.dumps(report)}", flush=True)
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    merged_dir = Path("/content/verispec_v21_merged")
    llama_dir = Path("/content/llama.cpp")
    bf16_gguf = Path("/content/verispec-gemma4-e4b-v2.1-bf16.gguf")
    q4_gguf = Path("/content/verispec-gemma4-e4b-v2.1-q4_k_m.gguf")

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    print(f"[stage4_v21] Merging {winner_alias} ({winner_lora}) into {args.student_model} (BF16)...", flush=True)
    try:
        from transformers import AutoModelForImageTextToText

        base = AutoModelForImageTextToText.from_pretrained(
            args.student_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="eager",
            trust_remote_code=True,
        )
    except Exception:
        base = AutoModelForCausalLM.from_pretrained(
            args.student_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="eager",
            trust_remote_code=True,
        )
    merged = PeftModel.from_pretrained(base, str(winner_lora)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    try:
        proc = AutoProcessor.from_pretrained(args.student_model, trust_remote_code=True)
        proc.save_pretrained(str(merged_dir))
        if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
            proc.tokenizer.save_pretrained(str(merged_dir))
    except Exception:
        tok = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
        tok.save_pretrained(str(merged_dir))

    del merged, base
    _free_cuda()

    if not llama_dir.exists():
        _run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(llama_dir)])

    missing_pkgs = [p for p in ("gguf", "sentencepiece", "protobuf") if importlib.util.find_spec(p) is None]
    if missing_pkgs:
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])

    _run_cmd(
        [
            sys.executable,
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outfile",
            str(bf16_gguf),
            "--outtype",
            "bf16",
        ]
    )

    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    if not quant_bin.exists():
        try:
            _run_cmd(["cmake", "-B", "build"], cwd=llama_dir)
            _run_cmd(
                ["cmake", "--build", "build", "--target", "llama-quantize", f"-j{os.cpu_count() or 4}"],
                cwd=llama_dir,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            print(
                f"[stage4_v21] WARNING: llama-quantize cmake build failed ({exc}). "
                f"Preserving BF16 GGUF at {bf16_gguf}.",
                flush=True,
            )

    if quant_bin.exists():
        _run_cmd([str(quant_bin), str(bf16_gguf), str(q4_gguf), "Q4_K_M"])
        if not _verify_gguf_magic(q4_gguf):
            raise RuntimeError(f"Exported GGUF failed magic-byte validation: {q4_gguf}")
        shutil.copy2(q4_gguf, final_drive_gguf)
        if not _verify_gguf_magic(final_drive_gguf):
            raise RuntimeError(f"Copied Drive GGUF failed magic-byte validation: {final_drive_gguf}")
        size_bytes = final_drive_gguf.stat().st_size
        report = {
            "stage": "stage4_v21_merge_and_gguf",
            "mock": False,
            "status": "ok",
            "winner_alias": winner_alias,
            "winner_lora_dir": str(winner_lora),
            "merged_dir": str(merged_dir),
            "bf16_gguf": str(bf16_gguf),
            "local_q4_gguf": str(q4_gguf),
            "gguf_path": str(final_drive_gguf),
            "size_bytes": size_bytes,
            "size_gb": round(size_bytes / (1024**3), 3),
            "magic_ok": True,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    else:
        fallback_drive_bf16 = gguf_out_dir / "verispec-gemma4-e4b-v2.1-bf16.gguf"
        if bf16_gguf.exists() and _verify_gguf_magic(bf16_gguf):
            shutil.copy2(bf16_gguf, fallback_drive_bf16)
        size_bytes = fallback_drive_bf16.stat().st_size if fallback_drive_bf16.exists() else 0
        report = {
            "stage": "stage4_v21_merge_and_gguf",
            "mock": False,
            "status": "bf16_only_cmake_failed",
            "winner_alias": winner_alias,
            "winner_lora_dir": str(winner_lora),
            "merged_dir": str(merged_dir),
            "bf16_gguf": str(bf16_gguf),
            "gguf_path": str(fallback_drive_bf16),
            "size_bytes": size_bytes,
            "size_gb": round(size_bytes / (1024**3), 3),
            "magic_ok": _verify_gguf_magic(fallback_drive_bf16),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    _write_json(report_path, report)
    print(f"[stage4_v21] Done: {json.dumps(report)}", flush=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable 2-Stage Sequential Distillation Engine (Qwen3.8-27B -> Gemma-4-26B-A4B -> Gemma-4-E4B-it)."
    )
    parser.add_argument("--stage", required=True, choices=ALL_STAGES)
    parser.add_argument("--train-dataset", default="data/verispec_distill_v2_train.jsonl")
    parser.add_argument("--eval-dataset", default="data/verispec_realworld_120.jsonl")
    parser.add_argument("--work-dir", default="/content/drive/MyDrive/verispec_colab/distill_v2")
    parser.add_argument("--student-model", default="google/gemma-4-E4B-it")
    parser.add_argument("--qwen-teacher", default="cyankiwi/Qwen3.8-27B-AWQ-INT4")
    parser.add_argument("--gemma-teacher", default="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit")
    parser.add_argument("--max-model-len", type=int, default=24576)
    parser.add_argument("--train-max-seq-len", type=int, default=6144)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    parser.add_argument("--limit", type=int, default=0, help="Optional row limit for smoke tests (0 = all).")
    parser.add_argument("--mock", action="store_true", help="Fast local dry-run without GPU/vLLM/torch training.")
    parser.add_argument("--force", action="store_true", help="Re-run stage even if sentinel output already exists.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    vram_gb, gpu_name = detect_gpu()
    print(
        f"[distill_v2] stage={args.stage} mock={args.mock} gpu={gpu_name} ({vram_gb:.1f} GB) work_dir={args.work_dir}",
        flush=True,
    )

    dispatch = {
        "stage1a_qwen_traces": run_stage1a_qwen_traces,
        "stage1b_train_qwen_student": run_stage1b_train_qwen_student,
        "stage2a_mine_student_gaps": run_stage2a_mine_student_gaps,
        "stage2b_gemma_gap_teacher": run_stage2b_gemma_gap_teacher,
        "stage2c_train_gemma_gapclose": run_stage2c_train_gemma_gapclose,
        "stage3_eval_and_antiforget": run_stage3_eval_and_antiforget,
        "stage4_merge_and_gguf": run_stage4_merge_and_gguf,
        "stage2a_v21_mine_cegis_gaps": run_stage2a_v21_mine_cegis_gaps,
        "stage2b_v21_gemma_balanced": run_stage2b_v21_gemma_balanced,
        "stage2c_v21_train": run_stage2c_v21_train,
        "stage3_v21_eval_and_antiforget": run_stage3_v21_eval_and_antiforget,
        "stage4_v21_merge_and_gguf": run_stage4_v21_merge_and_gguf,
    }
    dispatch[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
