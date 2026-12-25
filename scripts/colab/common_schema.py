"""Shared prompts, JSON schema, ChatML normalizer, and GPU model selector for VeriSpec Colab distillation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from verispec.schemas import Claim, ClaimType, Counterexample

VERISPEC_SYSTEM_PROMPT = (
    "You are VeriSpec, a deterministic specification-repair engine. "
    "Given a sliced ground-truth context from a repository, the original specification claims, "
    "and any verifier counterexamples, repair the claims so that EVERY claim is strictly faithful "
    "to the ground-truth context with zero violations and zero collateral regressions. "
    "Preserve all already-valid claims unchanged. "
    "Respond ONLY with a single valid JSON object matching the required schema. "
    "Do not wrap the JSON in markdown fences or include prose outside the JSON object."
)

VERISPEC_REPAIR_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "VeriSpecRepairOutput",
    "type": "object",
    "additionalProperties": False,
    "required": ["concise_reasoning", "repaired_claims", "repaired_text"],
    "properties": {
        "concise_reasoning": {
            "type": "string",
            "description": "Brief explanation referencing exact ground-truth fact IDs used for each repair.",
        },
        "repaired_claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "claim_id",
                    "claim_type",
                    "text",
                    "target",
                    "attributes",
                    "source_span",
                ],
                "properties": {
                    "claim_id": {"type": "string"},
                    "claim_type": {
                        "type": "string",
                        "enum": [ct.value for ct in ClaimType],
                    },
                    "text": {"type": "string"},
                    "target": {"type": "string"},
                    "attributes": {"type": "object"},
                    "source_span": {"type": "string"},
                },
            },
        },
        "repaired_text": {
            "type": "string",
            "description": "Final repaired specification text reflecting all repaired_claims.",
        },
    },
}

_THINK_BLOCK_RE = re.compile(
    r"<think>.*?</think>"
    r"|<thought>.*?</thought>"
    r"|<\|thought\|>.*?(?:<\|/thought\|>|<thought\|>)"
    r"|<\|channel>thought\s*\n.*?<channel\|>",
    re.DOTALL | re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class TeacherModelSpec:
    role: str
    model_id: str
    dtype: str
    load_in_4bit: bool
    quantization: str | None
    gpu_tier: str


def detect_gpu() -> tuple[float, str]:
    """Return (total_vram_gb, gpu_name) for the primary CUDA GPU, or (0.0, 'cpu')."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0, "cpu"
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
        return vram_gb, str(props.name)
    except Exception:
        return 0.0, "cpu"


def select_teacher_model(role: str, vram_gb: float, gpu_name: str = "") -> TeacherModelSpec:
    """Select an appropriate teacher checkpoint and quantization strategy for the GPU.

    Raises RuntimeError if VRAM < 20 GB to prevent silently downgrading teacher quality
    on T4 (16 GB) or CPU instances.
    """
    norm_role = role.strip().lower()
    if norm_role in {"stage1", "gemma", "gemma4"}:
        canon_role = "gemma"
    elif norm_role in {"stage2", "qwen", "qwen3.8"}:
        canon_role = "qwen"
    else:
        raise ValueError(f"Unsupported teacher role: {role!r}. Expected 'gemma' or 'qwen'.")

    if vram_gb < 20.0:
        raise RuntimeError(
            f"Insufficient VRAM ({vram_gb:.1f} GB on {gpu_name or 'unknown'}) for teacher role "
            f"'{canon_role}'. Teacher distillation requires >= 20 GB VRAM (L4 24GB, A100 80GB, "
            f"G4, or H100). Refusing to silently downgrade on T4 16GB."
        )

    gpu_lower = gpu_name.lower()
    is_hopper = any(tok in gpu_lower for tok in ("h100", "h200", "hopper"))

    if canon_role == "gemma":
        if vram_gb >= 75.0:
            return TeacherModelSpec(
                role="gemma",
                model_id="google/gemma-4-26B-A4B-it",
                dtype="bfloat16",
                load_in_4bit=False,
                quantization=None,
                gpu_tier="high_vram_bf16",
            )
        return TeacherModelSpec(
            role="gemma",
            model_id="cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit",
            dtype="bfloat16",
            load_in_4bit=False,
            quantization="compressed-tensors",
            gpu_tier="l4_4bit",
        )

    # canon_role == "qwen"
    if vram_gb >= 75.0 and is_hopper:
        return TeacherModelSpec(
            role="qwen",
            model_id="Qwen/Qwen3.8-27B-FP8",
            dtype="auto",
            load_in_4bit=False,
            quantization="fp8",
            gpu_tier="hopper_fp8",
        )
    if vram_gb >= 75.0:
        return TeacherModelSpec(
            role="qwen",
            model_id="Qwen/Qwen3.8-27B",
            dtype="bfloat16",
            load_in_4bit=False,
            quantization=None,
            gpu_tier="high_vram_bf16",
        )
    return TeacherModelSpec(
        role="qwen",
        model_id="cyankiwi/Qwen3.8-27B-AWQ-INT4",
        dtype="bfloat16",
        load_in_4bit=False,
        quantization="compressed-tensors",
        gpu_tier="l4_4bit",
    )


def _to_plain_dict(item: Any) -> dict[str, Any]:
    if hasattr(item, "model_dump"):
        return item.model_dump(mode="json")
    if isinstance(item, dict):
        return item
    raise TypeError(f"Expected Pydantic model or dict, got {type(item).__name__}")


def coerce_claims(items: Sequence[Claim | dict[str, Any]]) -> list[Claim]:
    """Convert raw dicts or Claim objects into validated Claim instances."""
    claims: list[Claim] = []
    for item in items:
        if isinstance(item, Claim):
            claims.append(item)
        else:
            claims.append(Claim.model_validate(item))
    return claims


def build_repair_user_prompt(
    sliced_context: str,
    original_claims: Sequence[Claim | dict[str, Any]],
    counterexamples: Sequence[Counterexample | dict[str, Any]] | None = None,
) -> str:
    """Build the canonical user prompt shared identically by Stage 1, Stage 2, Student, and Eval."""
    claims_json = json.dumps([_to_plain_dict(c) for c in original_claims], indent=2, ensure_ascii=False)
    cx_list = [_to_plain_dict(cx) for cx in (counterexamples or [])]
    cx_json = json.dumps(cx_list, indent=2, ensure_ascii=False) if cx_list else "[]"

    return (
        "### SLICED_GROUND_TRUTH_CONTEXT\n"
        f"{sliced_context.strip()}\n\n"
        "### ORIGINAL_CLAIMS_JSON\n"
        f"{claims_json}\n\n"
        "### VERIFIER_COUNTEREXAMPLES_JSON\n"
        f"{cx_json}\n\n"
        "### OUTPUT_JSON_SCHEMA\n"
        f"{json.dumps(VERISPEC_REPAIR_JSON_SCHEMA, indent=2)}\n\n"
        "Return ONLY the repaired JSON object with keys: "
        "concise_reasoning, repaired_claims, repaired_text."
    )


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract and parse the outermost JSON object from raw model output."""
    if not raw_text:
        return None
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()

    # Direct parse first.
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try markdown fenced blocks.
    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # Fallback: span from first '{' to last '}'.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def parse_repaired_payload(
    raw_text: str,
) -> tuple[dict[str, Any] | None, list[Claim], str, str]:
    """Parse raw model text into (payload_dict, repaired_claims, repaired_text, concise_reasoning)."""
    payload = extract_json_object(raw_text)
    if payload is None:
        return None, [], "", ""

    raw_claims = payload.get("repaired_claims")
    if not isinstance(raw_claims, list):
        return payload, [], str(payload.get("repaired_text", "")), str(payload.get("concise_reasoning", ""))

    repaired_claims: list[Claim] = []
    for item in raw_claims:
        if not isinstance(item, dict):
            return payload, [], "", str(payload.get("concise_reasoning", ""))
        try:
            repaired_claims.append(Claim.model_validate(item))
        except Exception:
            return payload, [], "", str(payload.get("concise_reasoning", ""))

    repaired_text = str(payload.get("repaired_text", ""))
    concise_reasoning = str(payload.get("concise_reasoning", ""))
    return payload, repaired_claims, repaired_text, concise_reasoning


def normalize_trace_to_chatml(
    prompt: str,
    repaired_json: dict[str, Any] | str,
    concise_reasoning: str = "",
) -> dict[str, Any]:
    """Produce a single-style ChatML training record across Stage 1, Stage 2, and Student."""
    if isinstance(repaired_json, str):
        parsed = extract_json_object(repaired_json)
        if parsed is None:
            raise ValueError("repaired_json string is not a valid JSON object.")
        payload = dict(parsed)
    else:
        payload = dict(repaired_json)

    if concise_reasoning and not payload.get("concise_reasoning"):
        payload["concise_reasoning"] = concise_reasoning
    payload.setdefault("concise_reasoning", "")
    payload.setdefault("repaired_claims", [])
    payload.setdefault("repaired_text", "")

    assistant_content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return {
        "messages": [
            {"role": "system", "content": VERISPEC_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": assistant_content},
        ]
    }
