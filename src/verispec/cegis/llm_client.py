"""LLM client abstractions, OpenAI-compatible HTTP client, and deterministic CI mock."""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx

_THOUGHT_TAG_RE = re.compile(
    r"<(?:thought|think)>.*?</(?:thought|think)>"
    r"|<\|thought\|>.*?<thought\|>"
    r"|<\|channel>thought.*?<channel\|>",
    re.DOTALL | re.IGNORECASE,
)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_PROMPT_PAYLOAD_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_NONCE_PAYLOAD_RE = re.compile(
    r'<untrusted_data label="failing_claims_and_counterexamples" nonce="[0-9a-f]+">\s*'
    r"(\{.*?\})\s*</untrusted_data nonce=\"[0-9a-f]+\">",
    re.DOTALL,
)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse the first valid JSON object from an LLM response.

    Resiliently strips `<thought>` / `<think>` reasoning prefixes and fenced markdown blocks.
    """
    if not raw_text or not raw_text.strip():
        raise ValueError("LLM returned empty response; expected JSON object.")

    cleaned = _THOUGHT_TAG_RE.sub("", raw_text).strip()

    fenced = _FENCED_JSON_RE.search(cleaned)
    if fenced:
        candidate = fenced.group(1).strip()
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    # Try parsing the whole cleaned string directly
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Balanced-brace fallback scanning for first valid JSON object
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = cleaned[start : i + 1]
                        try:
                            parsed = json.loads(snippet)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break
        start = cleaned.find("{", start + 1)

    raise ValueError(f"Could not extract valid JSON object from response: {raw_text[:200]!r}")


class BaseLLMClient(ABC):
    """Abstract interface for JSON-producing LLM repair clients."""

    @abstractmethod
    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate a parsed JSON object given system and user prompts."""


class OpenAICompatibleClient(BaseLLMClient):
    """Client for OpenAI-compatible chat/completions APIs (Ollama, vLLM, SGLang)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "ollama",
        timeout: float = 120.0,
        client: httpx.Client | None = None,
        keep_alive: str | int | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._client = client
        self.keep_alive = keep_alive

    def _is_ollama_url(self) -> bool:
        lower = self.base_url.lower()
        return "localhost:11434" in lower or "127.0.0.1:11434" in lower

    def _resolve_keep_alive(self) -> str | int | None:
        if self.keep_alive is not None:
            return self.keep_alive
        env_val = os.getenv("VERISPEC_LLM_KEEP_ALIVE")
        if env_val is not None:
            cleaned = env_val.strip()
            return cleaned or "30s"
        if self._is_ollama_url():
            return "30s"
        return None

    def _endpoint_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "verispec_repair", "schema": schema},
            }

        keep_alive = self._resolve_keep_alive()
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        if self._client is not None:
            resp = self._client.post(self._endpoint_url(), json=payload, headers=headers, timeout=self.timeout)
        else:
            with httpx.Client(timeout=self.timeout) as http:
                resp = http.post(self._endpoint_url(), json=payload, headers=headers)

        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return extract_json_object(content)


def _apply_counterexample_repair(claim: dict[str, Any], ce: dict[str, Any]) -> dict[str, Any]:
    """Synthesize a deterministic grounded repair for a single claim from its counterexample."""
    updated = dict(claim)
    attrs = dict(updated.get("attributes") or {})
    vtype = str(ce.get("violation_type", ""))
    gt_val = str(ce.get("ground_truth_value", "")).strip()
    claim_type = str(updated.get("claim_type", ""))

    if vtype == "WRONG_HTTP_METHOD" and gt_val:
        first_ep = gt_val.split(",")[0].strip()
        parts = first_ep.split(None, 1)
        if len(parts) == 2:
            attrs["method"] = parts[0].upper()
            attrs["path"] = parts[1]
            updated["target"] = first_ep
            updated["text"] = f"Endpoint {first_ep}"

    elif vtype == "ENDPOINT_NOT_FOUND" and gt_val and gt_val != "absent":
        first_ep = gt_val.split(",")[0].strip()
        parts = first_ep.split(None, 1)
        if len(parts) == 2:
            attrs["method"] = parts[0].upper()
            attrs["path"] = parts[1]
            updated["target"] = first_ep
            updated["text"] = f"Endpoint {first_ep}"

    elif vtype == "ENDPOINT_HANDLER_MISMATCH" and gt_val:
        attrs["handler"] = gt_val.split(",")[0].strip()

    elif vtype == "STATUS_CODE_MISMATCH":
        if "default 200" in gt_val:
            code = 200
        else:
            m = re.search(r"\b([1-5]\d{2})\b", gt_val)
            code = int(m.group(1)) if m else 200
        attrs["status_code"] = code
        if "status_codes" in attrs:
            attrs["status_codes"] = [code]
        updated["text"] = f"{updated.get('target', '')} returns {code}"

    elif vtype == "PARAMETER_NOT_FOUND":
        nearest = str(ce.get("nearest_valid_evidence", ""))
        m = re.search(r"closest:\s*([^;,]+)", nearest)
        if m:
            new_name = m.group(1).strip()
            for k in ("name", "param", "param_name"):
                if k in attrs:
                    attrs[k] = new_name
            updated["text"] = f"Parameter {new_name} on {updated.get('target', '')}"

    elif vtype == "PARAMETER_REQUIRED_MISMATCH":
        attrs["required"] = "true" in gt_val.lower()

    elif vtype == "PARAMETER_LOCATION_MISMATCH" and "in=" in gt_val:
        loc = gt_val.split("in=", 1)[1].strip()
        if "in" in attrs:
            attrs["in"] = loc
        else:
            attrs["location"] = loc

    elif vtype == "PARAMETER_TYPE_MISMATCH" and ":" in gt_val:
        ptype = gt_val.split(":", 1)[1].strip()
        if "type" in attrs:
            attrs["type"] = ptype
        else:
            attrs["annotation"] = ptype

    elif vtype == "SYMBOL_NOT_FOUND" and gt_val and gt_val != "absent":
        new_sym = gt_val.split(",")[0].strip()
        updated["target"] = new_sym
        if "qualname" in attrs:
            attrs["qualname"] = new_sym
        updated["text"] = f"Symbol {new_sym}"

    elif vtype == "SYMBOL_ASYNC_MISMATCH":
        attrs["is_async"] = "true" in gt_val.lower()

    elif vtype == "SYMBOL_PARAMS_MISMATCH":
        inner = gt_val.strip().strip("()")
        attrs["param_names"] = [p.strip() for p in inner.split(",") if p.strip()]

    elif vtype == "SYMBOL_RETURN_TYPE_MISMATCH":
        key = "return_type" if "return_type" in attrs else "return_annotation"
        attrs[key] = None if gt_val == "None" else gt_val

    elif vtype == "TABLE_NOT_FOUND" and gt_val and gt_val != "absent":
        new_tbl = gt_val.split(",")[0].strip()
        attrs["table"] = new_tbl
        if "." in str(updated.get("target", "")):
            col = str(updated["target"]).split(".", 1)[1]
            updated["target"] = f"{new_tbl}.{col}"
        else:
            updated["target"] = new_tbl

    elif vtype == "COLUMN_NOT_FOUND":
        nearest = str(ce.get("nearest_valid_evidence", ""))
        m = re.search(r"closest:\s*([^;,]+)", nearest)
        if m:
            new_col = m.group(1).strip()
            attrs["column"] = new_col
            if attrs.get("table"):
                updated["target"] = f"{attrs['table']}.{new_col}"

    elif vtype == "COLUMN_TYPE_MISMATCH":
        parts = gt_val.split(None, 1)
        if len(parts) == 2:
            key = "type" if "type" in attrs else "column_type"
            attrs[key] = parts[1].strip()

    elif vtype == "CONSTRAINT_MISMATCH":
        for flag in ("not_null", "primary_key", "unique"):
            if f"{flag}=" in gt_val:
                attrs[flag] = "true" in gt_val.split(f"{flag}=", 1)[1].lower()

    elif vtype == "FOREIGN_KEY_MISMATCH":
        if "foreign_key=" in gt_val:
            attrs["foreign_key"] = "true" in gt_val.split("foreign_key=", 1)[1].lower()
        elif gt_val and gt_val != "none":
            target_fk = gt_val.split(",")[0].strip()
            key = "foreign_key" if "foreign_key" in attrs else "references"
            attrs[key] = target_fk

    elif vtype == "INDEX_NOT_FOUND" and gt_val and gt_val != "absent":
        new_idx = gt_val.split(",")[0].strip()
        updated["target"] = new_idx
        attrs["index_name"] = new_idx

    elif vtype == "INDEX_TABLE_MISMATCH" and gt_val:
        attrs["table"] = gt_val

    elif vtype == "INDEX_UNIQUE_MISMATCH":
        attrs["unique"] = "true" in gt_val.lower()

    elif vtype == "INDEX_COLUMNS_MISMATCH":
        inner = gt_val.strip().strip("()")
        attrs["columns"] = [c.strip() for c in inner.split(",") if c.strip()]

    elif vtype == "TEST_COUNT_MISMATCH" and "=" in gt_val:
        k, v = gt_val.split("=", 1)
        attrs[k.strip()] = int(v.strip())
        updated["text"] = f"Tests {k.strip()}={int(v.strip())}"

    elif vtype == "COVERAGE_MISMATCH" and "=" in gt_val:
        num = gt_val.split("=", 1)[1].strip().rstrip("%")
        attrs["coverage_pct"] = float(num)
        updated["text"] = f"Coverage {float(num):.1f}%"

    elif vtype in {"AUTH_GUARD_MISMATCH", "AUTH_GUARD_MISSING"}:
        if gt_val and gt_val != "none":
            first_guard = gt_val.split(",")[0].strip()
            if "auth_guards" in attrs and isinstance(attrs["auth_guards"], list):
                attrs["auth_guards"] = [g.strip() for g in gt_val.split(",") if g.strip()]
            elif "auth_scheme" in attrs:
                attrs["auth_scheme"] = first_guard
            elif "dependency" in attrs:
                attrs["dependency"] = first_guard
            else:
                attrs["auth_guard"] = first_guard
            if "required" in attrs:
                attrs["required"] = True
        else:
            attrs["required"] = False
            attrs.pop("auth_guard", None)
            attrs.pop("auth_guards", None)

    updated["attributes"] = attrs
    updated["claim_type"] = claim_type
    return updated


class DeterministicRepairMockClient(BaseLLMClient):
    """Offline deterministic mock client for CEGIS CI testing.

    Modes:
      - fail_first_n_rounds: returns unrepaired claims for the first N calls, then repairs.
      - inject_regression: optional dict representing a mutated passing claim to inject on call 1.
      - unrepairable: never fixes violations so CEGIS exhausts max_rounds and fails closed.
    """

    def __init__(
        self,
        fail_first_n_rounds: int = 0,
        inject_regression: dict[str, Any] | None = None,
        unrepairable: bool = False,
    ) -> None:
        self.fail_first_n_rounds = fail_first_n_rounds
        self.inject_regression = inject_regression
        self.unrepairable = unrepairable
        self.calls: int = 0

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.calls += 1
        match = _NONCE_PAYLOAD_RE.search(user_prompt) or _PROMPT_PAYLOAD_RE.search(user_prompt)
        if not match:
            return {"repaired_claims": []}

        payload = json.loads(match.group(1))
        failing_claims: list[dict[str, Any]] = payload.get("failing_claims", [])
        counterexamples: list[dict[str, Any]] = payload.get("counterexamples", [])

        if self.unrepairable or self.calls <= self.fail_first_n_rounds:
            return {"repaired_claims": failing_claims}

        by_id: dict[str, dict[str, Any]] = {c["claim_id"]: dict(c) for c in failing_claims}
        for ce in counterexamples:
            cid = ce.get("claim_id", "")
            if cid in by_id:
                by_id[cid] = _apply_counterexample_repair(by_id[cid], ce)

        repaired = list(by_id.values())
        if self.inject_regression is not None and self.calls == 1:
            repaired.append(dict(self.inject_regression))

        return {"repaired_claims": repaired}
