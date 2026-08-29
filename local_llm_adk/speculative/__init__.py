"""
Speculative Execution & Rollback Context Management Subsystem.
--------------------------------------------------------------
Provides versioned Epistemic Commitments (@EC), physical context truncation,
Negative Conflict Log generation, and Dual-Tier NLI Auditing.
"""

from local_llm_adk.speculative.context_manager import (
    EpistemicCommitment,
    SpeculativeContextManager,
)
from local_llm_adk.speculative.nli_auditor import (
    DualTierNLIAuditor,
    NLIVerdict,
)

__all__ = [
    "EpistemicCommitment",
    "SpeculativeContextManager",
    "DualTierNLIAuditor",
    "NLIVerdict",
]
