"""Immutable Pydantic v2 data contracts for VeriSpec."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ClaimType(str, Enum):
    ENDPOINT = "ENDPOINT"
    PARAMETER = "PARAMETER"
    RESPONSE_STATUS = "RESPONSE_STATUS"
    SYMBOL_SIGNATURE = "SYMBOL_SIGNATURE"
    DB_SCHEMA = "DB_SCHEMA"
    DB_INDEX = "DB_INDEX"
    TEST_METRIC = "TEST_METRIC"
    AUTH_GUARD = "AUTH_GUARD"


class Claim(BaseModel):
    model_config = ConfigDict(frozen=True)

    claim_id: str
    claim_type: ClaimType
    text: str
    target: str
    attributes: dict[str, Any] = Field(default_factory=dict)
    source_span: str = ""


class ArtifactBundle(BaseModel):
    model_config = ConfigDict(frozen=True)

    repo_id: str
    python_files: dict[str, str] = Field(default_factory=dict)
    openapi_yaml: str = ""
    sql_ddl: str = ""
    pytest_log: str = ""
    git_diff: str = ""


class GroundTruthFact(BaseModel):
    model_config = ConfigDict(frozen=True)

    fact_id: str
    kind: str
    key: str
    file_path: str
    line_start: int = 1
    line_end: int = 1
    attributes: dict[str, Any] = Field(default_factory=dict)
    snippet: str


class SlicedContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    claim_id: str
    included_fact_ids: list[str]
    context_text: str
    full_token_estimate: int
    sliced_token_estimate: int
    token_reduction_pct: float
    slice_latency_ms: float


class Counterexample(BaseModel):
    model_config = ConfigDict(frozen=True)

    claim_id: str
    violation_type: str
    severity: Literal["error", "warning"] = "error"
    claimed_value: str
    ground_truth_value: str
    nearest_valid_evidence: str
    repair_hint: str
    file_path: str = ""
    line_start: int = 0


class VerificationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    passed: bool
    total_claims: int
    verified_claims: int
    failed_claims: int
    counterexamples: list[Counterexample] = Field(default_factory=list)
    verify_latency_ms: float


class RemovedClaim(BaseModel):
    model_config = ConfigDict(frozen=True)

    claim_id: str
    claim_type: ClaimType
    original_text: str
    target: str = ""
    reason: str = ""
    violation_types: list[str] = Field(default_factory=list)
    round_idx: int = 1


class CEGISRound(BaseModel):
    model_config = ConfigDict(frozen=True)

    round_idx: int
    claims: list[Claim]
    verification: VerificationResult
    repaired_text: str
    removed_claim_ids: list[str] = Field(default_factory=list)


class CEGISResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    converged: bool
    initial_violations: int
    final_violations: int
    rounds_used: int
    collateral_regressions: int
    final_claims: list[Claim]
    final_text: str
    history: list[CEGISRound] = Field(default_factory=list)
    was_tainted: bool = False
    removed_claims: list[RemovedClaim] = Field(default_factory=list)
