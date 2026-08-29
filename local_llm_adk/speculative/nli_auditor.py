"""
Dual-Tier NLI Auditor: Fast-Matrix & Deep-LLM Zero-Shot Verifier.
----------------------------------------------------------------
Provides:
- Tier-1: Ultra-fast (< 15ms) Heuristic & Semantic Inversion Matrix.
- Tier-2: Deep-LLM (DeepSeek-R1 / Gemma 3n) Deliberative NLI Proof Engine.
"""

from __future__ import annotations

import logging
import re
import time
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("adk.speculative.nli")


class NLIVerdict(str, Enum):
    ENTAILMENT = "entailment"
    CONTRADICTION = "contradiction"
    NEUTRAL = "neutral"


# Known Semantic Contradiction & Polarity Inversion Pairs
POLARITY_OPPOSITES: List[Tuple[re.Pattern, re.Pattern]] = [
    (re.compile(r"\b(allowed|permitted|authorized|enable[ds]?)\b", re.I), re.compile(r"\b(forbidden|prohibited|disabled|banned|denied)\b", re.I)),
    (re.compile(r"\b(increase[ds]?|grow[s]?|upward|gain[s]?)\b", re.I), re.compile(r"\b(decrease[ds]?|drop[s]?|downward|loss(es)?|reduce[ds]?)\b", re.I)),
    (re.compile(r"\b(synchronous|blocking)\b", re.I), re.compile(r"\b(asynchronous|non-blocking)\b", re.I)),
    (re.compile(r"\b(linear|constant|o\(1\)|o\(n\))\b", re.I), re.compile(r"\b(exponential|quadratic|o\(n\^2\)|o\(2\^n\))\b", re.I)),
    (re.compile(r"\b(mutable|writable)\b", re.I), re.compile(r"\b(immutable|read-only|frozen)\b", re.I)),
    (re.compile(r"\b(always|guaranteed|deterministic)\b", re.I), re.compile(r"\b(never|impossible|stochastic|random)\b", re.I)),
    (re.compile(r"\b(true|valid|correct|success)\b", re.I), re.compile(r"\b(false|invalid|incorrect|failure|error)\b", re.I)),
]


class DualTierNLIAuditor:
    """
    Dual-Tier Natural Language Inference Auditor for Epistemic Commitments.
    """

    @classmethod
    def audit_fast_matrix(
        cls,
        premise: str,
        hypothesis: str,
    ) -> Tuple[NLIVerdict, float, str]:
        """
        Tier-1: Ultra-fast local NLI check (< 15ms).
        Detects clear logical inversions, contradictions, and direct overlaps.
        """
        p_clean = premise.lower().strip()
        h_clean = hypothesis.lower().strip()

        if not p_clean or not h_clean:
            return NLIVerdict.NEUTRAL, 0.5, "Empty proposition or premise"

        # Check for explicit negation inversion
        has_not_p = bool(re.search(r"\b(not|never|no|cannot|is not|does not)\b", p_clean))
        has_not_h = bool(re.search(r"\b(not|never|no|cannot|is not|does not)\b", h_clean))

        # Check polar opposite word pairs
        for pos_pat, neg_pat in POLARITY_OPPOSITES:
            if (pos_pat.search(p_clean) and neg_pat.search(h_clean)) or (neg_pat.search(p_clean) and pos_pat.search(h_clean)):
                return (
                    NLIVerdict.CONTRADICTION,
                    0.92,
                    f"Polarity inversion detected between '{pos_pat.pattern}' and '{neg_pat.pattern}'",
                )

        # Check direct token agreement vs disagreement
        p_tokens = set(re.findall(r"\b\w{4,}\b", p_clean))
        h_tokens = set(re.findall(r"\b\w{4,}\b", h_clean))

        if p_tokens and h_tokens:
            overlap = len(p_tokens.intersection(h_tokens)) / max(1, len(h_tokens))
            if overlap > 0.65 and (has_not_p == has_not_h):
                return NLIVerdict.ENTAILMENT, round(0.80 + 0.20 * overlap, 2), "High semantic token entailment agreement"
            elif overlap > 0.65 and (has_not_p != has_not_h):
                return NLIVerdict.CONTRADICTION, 0.88, "High semantic token overlap with conflicting negation polarity"

        return NLIVerdict.NEUTRAL, 0.50, "Neutral / requires empirical or deep LLM audit"

    @classmethod
    def audit_deep_llm(
        cls,
        premise: str,
        hypothesis: str,
        model: str = "deepseek-r1:1.5b",
    ) -> Tuple[NLIVerdict, float, str]:
        """
        Tier-2: Deep-LLM zero-shot NLI reasoning loop using DeepSeek-R1 or Gemma 3n.
        Produces formal verification verdict and rationale.
        """
        prompt = (
            f"You are a rigorous formal logic and NLI verifier.\n"
            f"Premise: \"{premise[:350]}\"\n"
            f"Hypothesis: \"{hypothesis[:350]}\"\n\n"
            f"Determine the relationship between the Premise and the Hypothesis:\n"
            f"- ENTAILMENT: The hypothesis is necessarily TRUE given the premise.\n"
            f"- CONTRADICTION: The hypothesis is directly FALSE or conflicts with the premise.\n"
            f"- NEUTRAL: The hypothesis is undetermined or unprovable from the premise.\n\n"
            f"Format your response as:\n"
            f"VERDICT: [ENTAILMENT or CONTRADICTION or NEUTRAL]\n"
            f"CONFIDENCE: [0.0 to 1.0]\n"
            f"REASON: [One sentence rationale]"
        )

        from local_llm_adk.architectures.base_architecture import query_local_ollama, sanitize_thinking_output

        res = query_local_ollama(
            model=model,
            prompt=prompt,
            temp=0.0,
            max_tokens=150,
        )
        raw_text = res.get("response", "")
        clean_text = sanitize_thinking_output(raw_text).get("clean_text", raw_text)

        # Parse Verdict
        verdict = NLIVerdict.NEUTRAL
        if "CONTRADICTION" in clean_text.upper():
            verdict = NLIVerdict.CONTRADICTION
        elif "ENTAILMENT" in clean_text.upper():
            verdict = NLIVerdict.ENTAILMENT

        # Parse Confidence
        conf_match = re.search(r"CONFIDENCE:\s*([\d\.]+)", clean_text, re.I)
        conf = float(conf_match.group(1)) if conf_match else (0.90 if verdict != NLIVerdict.NEUTRAL else 0.50)
        conf = max(0.0, min(1.0, conf))

        # Parse Reason
        reason_match = re.search(r"REASON:\s*(.*)", clean_text, re.I)
        reason = reason_match.group(1).strip() if reason_match else clean_text[:120].strip()

        return verdict, conf, reason
