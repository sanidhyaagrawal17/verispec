"""Zero-LLM deterministic claim verification engine for VeriSpec."""

from verispec.verifier.engine import StrictClaimVerifier
from verispec.verifier.rules import RULE_DISPATCH, verify_claim

__all__ = ["RULE_DISPATCH", "StrictClaimVerifier", "verify_claim"]
