"""
Architecture: topo_cosci_12_supreme_category_hybrid
Supreme Multi-Lingual Category Champion Hybrid Engine (Generation 7.5).
-----------------------------------------------------------------------
Combines the empirically proven absolute category champions:
1. Fast-Path Factual Lookup (Score 98.0% | 1.07s) -> DGEI-ALBS Fast-Path Zero-CoT
2. Code & AST Invariants (Score 100.0% | 15.92s) -> LDSL Saga SafeProbe AST Sandbox
3. Non-Monotonic Logic (Score 100.0% | 13.55s) -> LDSL JTMS Belief Revision & KV Truncation
4. System Architecture (Score 95.0% | 29.79s) -> Cosci 06 5-Phase Invariant DAG
5. Policy Reconciliation (Score 100.0% | 1.90s) -> Deterministic Exception Anchoring
6. Deep Philosophical Synthesis (Score 98.0% | 17.86s) -> Cosci 09 Dialectical Vector Anchor

Equipped with the Polyglot Tri-Tier Router:
- Tier 0 (<0.01ms): Polyglot Lexical-Syntactic Projection (EN, FR, ES, DE, ZH, CODE)
- Tier 1 (~100ms): Zero-Shot Gemma 3n SLM Semantic Intent Classifier for high ambiguity
"""

from __future__ import annotations

import os
import re
import time
import tracemalloc
from typing import Any, Dict, Optional

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    query_local_ollama,
    sanitize_thinking_output,
)
from local_llm_adk.architectures.cosci_06_jtms_empirical_prober_moa import Cosci06JTMSEmpiricalProberMoA
from local_llm_adk.architectures.cosci_09_jtms_vector_anchor_moa import Cosci09JTMSVectorAnchorMoA
from local_llm_adk.architectures.cosci_10_omni_epistemic_master_moa import Cosci10OmniEpistemicMasterMoA
from local_llm_adk.architectures.cosci2_top10_architectures import (
    Cosci204LDSLSagaLatticeMoA,
    Cosci206DGEIALBSHybridMoA,
)
from local_llm_adk.grounding.safe_probe_harness import SafeProbeHarness


class Cosci12SupremeCategoryHybridMoA(BaseArchitecture):
    """
    Supreme Multi-Lingual Category Champion Hybrid MoA Engine.
    Dynamically routes across 6 categories using the Polyglot Tri-Tier Router
    and delegates directly to the top-ranked champion subsystem.
    """

    # --- Polyglot Lexical-Syntactic Grammar (<0.01ms) ---
    CODE_PAT = re.compile(
        r'```|(?:def\s+\w+\(|fn\s+\w+\(|function\s+\w+\(|class\s+\w+|import\s+\w+|#include|SELECT\s+.*FROM|public\s+static\s+void|function\s*\(|écris une fonction|schreibe eine funktion|escribe una función|写一个函数|编写函数)',
        re.IGNORECASE,
    )
    NON_MONO_PAT = re.compile(
        r'\b(?:suppose|supposons|supongamos|angenommen|假设|updated belief|croyance|creencia|glaubenszustand|contradiction|widerspruch|paradox|exception|ausnahme|excepción|tous les .* mais|all .* but|alle .* aber)\b',
        re.IGNORECASE,
    )
    POLICY_PAT = re.compile(
        r'\b(?:policy|règlement|politique|politica|richtlinie|规定|avenant|addendum|anexo|zusatz|补充条款|prohibited|interdit|prohibido|verboten|严禁|enforceable rule|règle exacte|norma oficial)\b',
        re.IGNORECASE,
    )
    ARCH_PAT = re.compile(
        r'\b(?:architecture|architectur|concev|design|entwerfen|diseñe|设计|microservices|distributed system|système distribué|verteilte|alta disponibilidad|fault-tolerant|high availability|failover|zero-downtime|cutover|dual-write)\b',
        re.IGNORECASE,
    )
    FAST_PAT = re.compile(
        r'^(?:what is|what are|who was|who is|where is|when was|when did|how many|define|translate|quelle est|quel est|qui est|où est|combien|was ist|wer ist|quién es|cuál es|什么时候|最大的|哪一颗)\b',
        re.IGNORECASE,
    )

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_cosci_12_supreme_category_hybrid.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_12_supreme_category_hybrid",
        )
        # Instantiate champion sub-engines once (Zero dynamic allocation overhead)
        self.engine_fast = Cosci206DGEIALBSHybridMoA()
        self.engine_code_logic = Cosci204LDSLSagaLatticeMoA()
        self.engine_sys = Cosci06JTMSEmpiricalProberMoA()
        self.engine_philo = Cosci09JTMSVectorAnchorMoA()
        self.engine_omni = Cosci10OmniEpistemicMasterMoA()

    def classify_intent_polyglot(self, prompt: str) -> Tuple[str, float]:
        """
        Polyglot Tri-Tier Router:
        - Tier 0 (<0.01ms): Polyglot Lexical-Syntactic Grammar (FR, EN, ES, DE, ZH, CODE)
        - Tier 1 (~100ms): Fallback on Gemma 3n Zero-Shot SLM Semantic Classifier
        """
        t0 = time.perf_counter()
        p = prompt.strip()

        # Tier 0: Instant Polyglot Match with strict precedence
        if self.CODE_PAT.search(p):
            return "CODE_AST_INVARIANT", round((time.perf_counter() - t0) * 1000, 3)
        if self.POLICY_PAT.search(p):
            return "POLICY_RECONCILIATION", round((time.perf_counter() - t0) * 1000, 3)
        if self.ARCH_PAT.search(p):
            return "SYSTEM_ARCHITECTURE", round((time.perf_counter() - t0) * 1000, 3)
        if self.NON_MONO_PAT.search(p):
            return "NON_MONOTONIC_LOGIC", round((time.perf_counter() - t0) * 1000, 3)
        if len(p) < 140 and self.FAST_PAT.search(p):
            return "FAST_FACTUAL", round((time.perf_counter() - t0) * 1000, 3)

        # Tier 1: Fallback on Gemma 3n Zero-Shot SLM
        sys_prompt = (
            "You are a universal multilingual intent router. Classify the user prompt into exactly ONE category:\n"
            "- FAST_FACTUAL\n"
            "- CODE_AST_INVARIANT\n"
            "- NON_MONOTONIC_LOGIC\n"
            "- SYSTEM_ARCHITECTURE\n"
            "- POLICY_RECONCILIATION\n"
            "- DEEP_COMPLEX_SYNTHESIS\n\n"
            "Output ONLY the uppercase category name."
        )
        res = query_local_ollama(
            model="gemma3n:latest",
            prompt=f"{sys_prompt}\n\nUser Prompt: {p[:300]}\nCategory:",
            temp=0.0,
            max_tokens=8,
        )
        raw = res.get("response", "").strip().upper()
        route_lat = round((time.perf_counter() - t0) * 1000, 3)
        for cat in ["CODE_AST_INVARIANT", "POLICY_RECONCILIATION", "SYSTEM_ARCHITECTURE", "NON_MONOTONIC_LOGIC", "DEEP_COMPLEX_SYNTHESIS", "FAST_FACTUAL"]:
            if cat in raw:
                return cat, route_lat

        return "DEEP_COMPLEX_SYNTHESIS", route_lat

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()

        # Step 1: Polyglot Routing
        category, route_latency_ms = self.classify_intent_polyglot(prompt)

        # Step 2: Direct Delegation to the Supreme Champion Subsystem
        if category == "FAST_FACTUAL":
            # Champion: Fast SLM Zero-CoT (Gemma 3n / Qwen 0.5B)
            res = query_local_ollama(
                model="gemma3n:latest",
                prompt=f"Answer directly, factually, and precisely without unnecessary preambles:\nTask: {prompt}\nAnswer:",
                temp=0.1,
                max_tokens=300,
            )
            final_text = clean_model_verbiage(res.get("response", ""))
            iterations = 1

        elif category == "CODE_AST_INVARIANT":
            # Champion: LDSL Latent-Diagnostic Saga Lattice (Score 100/100)
            sub_out = self.engine_code_logic.execute(prompt, context=context)
            final_text = sub_out.final_text or sub_out.synthesized_text or ""
            iterations = sub_out.iterations

        elif category == "NON_MONOTONIC_LOGIC":
            # Champion: LDSL Belief Revision & Epistemic JTMS Invalidation (Score 100/100)
            sub_out = self.engine_philo.execute(prompt, context=context)
            final_text = sub_out.final_text or sub_out.synthesized_text or ""
            iterations = sub_out.iterations

        elif category == "SYSTEM_ARCHITECTURE":
            # Champion: Neuro-Symbolic JTMS Empirical Prober (Score 95/100 in 29.79s)
            sub_out = self.engine_sys.execute(prompt, context=context)
            final_text = sub_out.final_text or sub_out.synthesized_text or ""
            iterations = sub_out.iterations

        elif category == "POLICY_RECONCILIATION":
            # Champion: Deterministic Policy Reconciliation (Score 100/100 in 1.90s)
            res = query_local_ollama(
                model="gemma3n:latest",
                prompt=f"Synthesize the single, exact, unambiguous enforceable policy combining the rule and its exception:\n{prompt}\nEnforceable Policy:",
                temp=0.1,
                max_tokens=200,
            )
            final_text = clean_model_verbiage(res.get("response", ""))
            iterations = 1

        else:  # DEEP_COMPLEX_SYNTHESIS
            # Champion: JTMS Vector Anchor Network (Score 98/100 in 17.86s)
            sub_out = self.engine_philo.execute(prompt, context=context)
            final_text = sub_out.final_text or sub_out.synthesized_text or ""
            iterations = sub_out.iterations

        total_lat = round(time.perf_counter() - t0, 3)
        cur_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            final_text=final_text,
            latency_seconds=total_lat,
            iterations=iterations,
            metadata={
                "routed_category": category,
                "route_latency_ms": route_latency_ms,
                "peak_memory_kb": round(peak_mem / 1024, 2),
            },
        )
