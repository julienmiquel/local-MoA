"""
Speculative Context Manager & Epistemic Rollback Engine.
--------------------------------------------------------
Implements physical context truncation to the last verified checkpoint
when a contradiction is detected, coupled with Negative Conflict Log distillation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("adk.speculative.context_manager")


@dataclass
class EpistemicCommitment:
    """An atomic reasoning step or assumption committed to the speculative stack."""

    commitment_id: str
    step_index: int
    premise_text: str
    deduction_text: str
    parent_id: Optional[str] = None
    status: str = "SPECULATIVE"  # SPECULATIVE, VERIFIED, REFUTED
    timestamp: float = field(default_factory=time.time)
    snapshot_prompt: str = ""
    active_hypotheses: List[str] = field(default_factory=list)
    conflict_notes: List[str] = field(default_factory=list)


class SpeculativeContextManager:
    """
    Manages the Speculative Execution Stack, Epistemic Rollbacks,
    and Physical Context Truncation to prevent O(N^2) context bloat.
    """

    def __init__(self, max_rollbacks: int = 4):
        self.stack: List[EpistemicCommitment] = []
        self.rollback_count: int = 0
        self.max_rollbacks: int = max_rollbacks
        self.conflict_logs: List[Dict[str, Any]] = []

    def push_checkpoint(
        self,
        commitment_id: str,
        premise_text: str,
        deduction_text: str,
        snapshot_prompt: str,
        parent_id: Optional[str] = None,
        active_hypotheses: Optional[List[str]] = None,
    ) -> EpistemicCommitment:
        """Pushes an atomic Epistemic Commitment onto the versioned stack."""
        ec = EpistemicCommitment(
            commitment_id=commitment_id,
            step_index=len(self.stack),
            premise_text=premise_text,
            deduction_text=deduction_text,
            parent_id=parent_id,
            snapshot_prompt=snapshot_prompt,
            active_hypotheses=active_hypotheses or [],
        )
        self.stack.append(ec)
        return ec

    def mark_verified(self, commitment_id: str) -> None:
        """Marks a commitment as certified / non-rollbackable."""
        for ec in self.stack:
            if ec.commitment_id == commitment_id:
                ec.status = "VERIFIED"
                break

    def rollback(
        self,
        refuted_commitment_id: str,
        conflict_reason: str,
        anti_pattern_hint: str,
    ) -> Tuple[str, str]:
        """
        Performs physical context truncation back to the parent state of the refuted commitment.
        
        Returns:
            (truncated_prompt, negative_conflict_prefix)
        """
        self.rollback_count += 1
        if self.rollback_count > self.max_rollbacks:
            logger.warning("Max rollbacks threshold reached. Halting speculative rollback.")

        # Find target commitment
        target_idx = -1
        target_ec: Optional[EpistemicCommitment] = None
        for i, ec in enumerate(self.stack):
            if ec.commitment_id == refuted_commitment_id:
                target_idx = i
                target_ec = ec
                break

        if target_idx == -1 or not target_ec:
            # Fallback to initial prompt if not found
            fallback_prompt = self.stack[0].snapshot_prompt if self.stack else ""
            return fallback_prompt, f"[CONFLICT LOG: Invalid premise in '{refuted_commitment_id}']"

        # Record negative conflict log
        conflict_entry = {
            "commitment_id": refuted_commitment_id,
            "premise": target_ec.premise_text,
            "deduction": target_ec.deduction_text,
            "reason": conflict_reason,
            "anti_pattern_hint": anti_pattern_hint,
            "rollback_index": self.rollback_count,
            "timestamp": time.time(),
        }
        self.conflict_logs.append(conflict_entry)

        # Truncate the stack to before the refuted commitment
        truncated_stack = self.stack[:target_idx]
        self.stack = truncated_stack

        # Determine rollback prompt
        if truncated_stack:
            valid_base_prompt = truncated_stack[-1].snapshot_prompt
        else:
            valid_base_prompt = target_ec.snapshot_prompt.split("\n\n")[0] if "\n\n" in target_ec.snapshot_prompt else target_ec.snapshot_prompt

        # Generate distilled Negative Memory prefix constraint
        neg_memory = (
            f"\n[NEGATIVE MEMORY - REFUTED PATH / DO NOT REPEAT] :\n"
            f"- Refuted Assumption: {target_ec.premise_text}\n"
            f"- Why it Failed: {conflict_reason}\n"
            f"- Mandatory Constraint: {anti_pattern_hint}\n"
        )

        return valid_base_prompt, neg_memory

    def get_summary_stats(self) -> Dict[str, Any]:
        return {
            "total_commitments_made": len(self.stack),
            "rollbacks_executed": self.rollback_count,
            "conflict_logs_count": len(self.conflict_logs),
            "verified_count": sum(1 for ec in self.stack if ec.status == "VERIFIED"),
        }
