"""StrictClaimVerifier: deterministic zero-LLM verifier orchestrator."""

from __future__ import annotations

import time

from verispec.ground_truth.slicer import GroundTruthGraph
from verispec.schemas import ArtifactBundle, Claim, Counterexample, VerificationResult
from verispec.verifier.rules import verify_claim


class StrictClaimVerifier:
    """Verifies a batch of Claims deterministically against a GroundTruthGraph."""

    def __init__(self, source: GroundTruthGraph | ArtifactBundle) -> None:
        if isinstance(source, GroundTruthGraph):
            self.graph = source
        elif isinstance(source, ArtifactBundle):
            self.graph = GroundTruthGraph(source)
        else:
            raise TypeError(
                f"Expected GroundTruthGraph or ArtifactBundle, got {type(source).__name__}"
            )

    def verify(self, claims: list[Claim]) -> VerificationResult:
        t0 = time.perf_counter()
        all_counterexamples: list[Counterexample] = []
        verified_claims = 0
        failed_claims = 0

        for claim in claims:
            ces = verify_claim(claim, self.graph)
            if ces:
                failed_claims += 1
                all_counterexamples.extend(ces)
            else:
                verified_claims += 1

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return VerificationResult(
            passed=(failed_claims == 0),
            total_claims=len(claims),
            verified_claims=verified_claims,
            failed_claims=failed_claims,
            counterexamples=all_counterexamples,
            verify_latency_ms=latency_ms,
        )
