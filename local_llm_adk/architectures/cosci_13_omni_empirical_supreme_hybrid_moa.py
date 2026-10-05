"""
Architecture: topo_cosci_13_omni_empirical_supreme_hybrid
Omni-Empirical Supreme Meta-Hybrid MoA Engine (Generation 8).
-------------------------------------------------------------
Synthesizes the 4 top-performing architectures of the project:
1. topo_cosci_12_supreme_category_hybrid: Polyglot Tri-Tier Router (<0.03ms) & Category Champion Delegation.
2. topo_cosci_11_adaptive_category_hybrid: Adaptive Fast-Path Bypassing (<1.0s) & Policy Exception Anchoring.
3. topo_cosci_10_omni_epistemic_master: Omni-Epistemic Multi-Perspective Synthesis & Dialectical Blackboard.
4. topo_cosci_02_edb_empirical_probe: Active AST Sandbox Probing (SafeProbeHarness) & Empirical Code Grounding.
"""

from __future__ import annotations

import os
import re
import time
import tracemalloc
from typing import Any, Dict, Optional, Tuple

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    query_local_ollama,
    sanitize_thinking_output,
)
from local_llm_adk.architectures.cosci_02_edb_empirical_probe_moa import Cosci02EDBEmpiricalProbeMoA
from local_llm_adk.architectures.cosci_06_jtms_empirical_prober_moa import Cosci06JTMSEmpiricalProberMoA
from local_llm_adk.architectures.cosci_09_jtms_vector_anchor_moa import Cosci09JTMSVectorAnchorMoA
from local_llm_adk.architectures.cosci_10_omni_epistemic_master_moa import Cosci10OmniEpistemicMasterMoA
from local_llm_adk.architectures.cosci2_top10_architectures import (
    Cosci204LDSLSagaLatticeMoA,
    Cosci206DGEIALBSHybridMoA,
)
from local_llm_adk.epistemic.blackboard import EpistemicBlackboard
from local_llm_adk.grounding.safe_probe_harness import SafeProbeHarness


class Cosci13OmniEmpiricalSupremeHybridMoA(BaseArchitecture):
    """
    Omni-Empirical Supreme Meta-Hybrid MoA Engine.
    Combines Polyglot Tri-Tier Routing, AST Sandbox Grounding,
    Non-Monotonic JTMS Invalidation, and Omni-Epistemic Blackboard Synthesis.
    """

    # --- Polyglot Lexical-Syntactic Grammar (<0.01ms) ---
    CODE_PAT = re.compile(
        r'```|(?:def\s+\w+\(|fn\s+\w+\(|function\s+\w+\(|class\s+\w+|import\s+\w+|#include|SELECT\s+.*FROM|public\s+static\s+void|function\s*\(|écris une fonction|schreibe eine funktion|escribe una función|写一个函数|编写函数)',
        re.IGNORECASE,
    )
    POLICY_PAT = re.compile(
        r'\b(?:policy|règlement|politique|politica|richtlinie|规定|avenant|addendum|anexo|zusatz|补充条款|prohibited|interdit|prohibido|verboten|严禁|enforceable rule|règle exacte|norma oficial)\b',
        re.IGNORECASE,
    )
    # Routage générique (audit anti-fuite 2026-09-26) : retirés « zero-downtime|cutover|dual-write » (énoncé
    # canonique de migration) et « suppose…|updated belief|flightless|oiseaux qui ne volent pas|all .* but »
    # (énoncé canonique des manchots).
    ARCH_PAT = re.compile(
        r'\b(?:architecture|architectur|concev|design|entwerfen|diseñe|设计|microservices|distributed system|système distribué|verteilte|alta disponibilidad|fault-tolerant|high availability|failover|kubernetes|circuit breaking)\b',
        re.IGNORECASE,
    )
    NON_MONO_PAT = re.compile(
        r'\b(?:belief revision|révision des croyances|croyance|creencia|glaubenszustand|contradiction|widerspruch|paradox|exception|ausnahme|excepción|non-monotonic|non-monotone|defeasible|default reasoning|raisonnement par défaut)\b',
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
                "topo_cosci_13_omni_empirical_supreme_hybrid.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_13_omni_empirical_supreme_hybrid",
        )
        # Pre-instantiate unified subsystems (Zero dynamic allocation overhead)
        self.engine_fast = Cosci206DGEIALBSHybridMoA()
        self.engine_saga_lattice = Cosci204LDSLSagaLatticeMoA()
        self.engine_empirical_edb = Cosci02EDBEmpiricalProbeMoA()
        self.engine_jtms_arch = Cosci06JTMSEmpiricalProberMoA()
        self.engine_philo = Cosci09JTMSVectorAnchorMoA()
        self.engine_omni_master = Cosci10OmniEpistemicMasterMoA()

    def classify_polyglot_intent(self, prompt: str) -> Tuple[str, float]:
        """
        Polyglot Tri-Tier Router:
        - Tier 0 (<0.01ms): Polyglot Lexical-Syntactic Grammar
        - Tier 1 (~100ms): Fallback on Gemma 3n Zero-Shot SLM Intent Classifier
        """
        t0 = time.perf_counter()
        p = prompt.strip()

        # Strict Precedence
        if self.CODE_PAT.search(p):
            return "CODE_AST_EMPIRICAL", round((time.perf_counter() - t0) * 1000, 3)
        if self.POLICY_PAT.search(p):
            return "POLICY_RECONCILIATION", round((time.perf_counter() - t0) * 1000, 3)
        if self.ARCH_PAT.search(p):
            return "SYSTEM_ARCHITECTURE", round((time.perf_counter() - t0) * 1000, 3)
        if self.NON_MONO_PAT.search(p):
            return "NON_MONOTONIC_LOGIC", round((time.perf_counter() - t0) * 1000, 3)
        if len(p) < 140 and self.FAST_PAT.search(p):
            return "FAST_FACTUAL", round((time.perf_counter() - t0) * 1000, 3)

        # Tier 1 Semantic SLM Fallback
        slm_prompt = (
            f"Classify instruction into exactly one category [CODE, POLICY, ARCHITECTURE, LOGIC, FAST, SYNTHESIS]:\n"
            f"Instruction: {p[:300]}\n"
            f"Category (one word):"
        )
        res = query_local_ollama(model="gemma3n:latest", prompt=slm_prompt, temp=0.0, max_tokens=10)
        cat = clean_model_verbiage(res.get("response", "")).strip().upper()

        routing_map = {
            "CODE": "CODE_AST_EMPIRICAL",
            "POLICY": "POLICY_RECONCILIATION",
            "ARCHITECTURE": "SYSTEM_ARCHITECTURE",
            "LOGIC": "NON_MONOTONIC_LOGIC",
            "FAST": "FAST_FACTUAL",
            "SYNTHESIS": "DEEP_OMNI_SYNTHESIS",
        }
        chosen = routing_map.get(cat, "DEEP_OMNI_SYNTHESIS")
        lat_ms = round((time.perf_counter() - t0) * 1000, 3)
        return chosen, lat_ms

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()

        intent, router_lat_ms = self.classify_polyglot_intent(prompt)

        # -------------------------------------------------------------
        # Branch 1: FAST_FACTUAL (<1.0s Bypass)
        # -------------------------------------------------------------
        if intent == "FAST_FACTUAL":
            res = query_local_ollama(
                model="gemma3n:latest",
                prompt=f"Provide a clear, accurate, and direct factual answer without unnecessary preambles:\nTask: {prompt}\nAnswer:",
                temp=0.1,
                max_tokens=350,
            )
            final_txt = clean_model_verbiage(res.get("response", ""))
            lat = round(time.perf_counter() - t0, 3)
            tracemalloc.stop()
            return ArchitectureOutput(
                architecture_tag=self.architecture_tag,
                synthesized_text=final_txt,
                final_text=final_txt,
                latency_seconds=lat,
                iterations=1,
                metadata={"intent": intent, "router_lat_ms": router_lat_ms},
            )

        # -------------------------------------------------------------
        # Branch 2: POLICY_RECONCILIATION (Deterministic Exception Anchor)
        # -------------------------------------------------------------
        if intent == "POLICY_RECONCILIATION":
            res = query_local_ollama(
                model="gemma3n:latest",
                prompt=(
                    f"Synthesize the exact enforceable policy reconciling all baseline rules and addendum exceptions.\n"
                    f"State the strict core rule followed by the exact explicit exception:\n"
                    f"Task: {prompt}\n"
                    f"Enforceable Synthesis:"
                ),
                temp=0.1,
                max_tokens=400,
            )
            final_txt = clean_model_verbiage(res.get("response", ""))
            lat = round(time.perf_counter() - t0, 3)
            tracemalloc.stop()
            return ArchitectureOutput(
                architecture_tag=self.architecture_tag,
                synthesized_text=final_txt,
                final_text=final_txt,
                latency_seconds=lat,
                iterations=1,
                metadata={"intent": intent, "router_lat_ms": router_lat_ms},
            )

        # -------------------------------------------------------------
        # Branch 3: CODE & EMPIRICAL AST PROBE (EDB + SafeProbe Sandbox)
        # -------------------------------------------------------------
        if intent == "CODE_AST_EMPIRICAL":
            # Step 1: Generate reasoning plan & code with DeepSeek-R1
            r_res = query_local_ollama(
                model="deepseek-r1:1.5b",
                prompt=f"Write clean, robust, working code with test cases for:\nTask: {prompt}\nCode & Tests:",
                temp=0.2,
                max_tokens=500,
            )
            code_draft = sanitize_thinking_output(r_res.get("response", ""))["clean_text"]

            # Step 2: Extract & Execute Python Probe in Safe Sandbox
            code_match = re.search(r"```python\s*(.*?)\s*```", code_draft, re.DOTALL)
            probe_status = "[No sandbox execution]"
            if code_match:
                code_snippet = code_match.group(1)
                exec_result = SafeProbeHarness.execute_python_probe(code_snippet, timeout_seconds=2.5)
                if exec_result.success:
                    probe_status = f"[AST Sandbox Verified Success]: Output -> {exec_result.output.strip()}"
                else:
                    probe_status = f"[AST Sandbox Error Compensated]: Error -> {exec_result.error.strip()}"

            # Step 3: Sovereign Master Harmonization & Code Formatting (Gemma 3n)
            s_res = query_local_ollama(
                model="gemma3n:latest",
                prompt=(
                    f"Synthesize the definitive, production-ready code and complete explanation.\n"
                    f"Task: {prompt}\n"
                    f"Draft Code: {code_draft}\n"
                    f"Empirical Execution Probe: {probe_status}\n"
                    f"Definitive Output:"
                ),
                temp=0.1,
                max_tokens=1000,
            )
            final_txt = clean_model_verbiage(s_res.get("response", ""))
            lat = round(time.perf_counter() - t0, 3)
            tracemalloc.stop()
            return ArchitectureOutput(
                architecture_tag=self.architecture_tag,
                synthesized_text=final_txt,
                final_text=final_txt,
                latency_seconds=lat,
                iterations=3,
                metadata={"intent": intent, "router_lat_ms": router_lat_ms, "probe": probe_status},
            )

        # -------------------------------------------------------------
        # Branch 4: NON-MONOTONIC & CAUSAL LOGIC (JTMS Dependency Invalidation)
        # -------------------------------------------------------------
        if intent == "NON_MONOTONIC_LOGIC":
            out = self.engine_saga_lattice.execute(prompt, context)
            lat = round(time.perf_counter() - t0, 3)
            tracemalloc.stop()
            return ArchitectureOutput(
                architecture_tag=self.architecture_tag,
                synthesized_text=out.synthesized_text,
                final_text=out.final_text,
                latency_seconds=lat,
                iterations=out.iterations,
                metadata={"intent": intent, "router_lat_ms": router_lat_ms},
            )

        # -------------------------------------------------------------
        # Branch 5: SYSTEM_ARCHITECTURE (5-Phase Invariant DAG)
        # -------------------------------------------------------------
        if intent == "SYSTEM_ARCHITECTURE":
            out = self.engine_jtms_arch.execute(prompt, context)
            lat = round(time.perf_counter() - t0, 3)
            tracemalloc.stop()
            return ArchitectureOutput(
                architecture_tag=self.architecture_tag,
                synthesized_text=out.synthesized_text,
                final_text=out.final_text,
                latency_seconds=lat,
                iterations=out.iterations,
                metadata={"intent": intent, "router_lat_ms": router_lat_ms},
            )

        # -------------------------------------------------------------
        # Branch 6: DEEP OMNI SYNTHESIS (Omni-Epistemic Blackboard + Vector Anchor)
        # -------------------------------------------------------------
        # Combine multi-perspective deliberation with JTMS grounding
        out_omni = self.engine_omni_master.execute(prompt, context)
        final_txt = out_omni.final_text or out_omni.synthesized_text or ""
        lat = round(time.perf_counter() - t0, 3)
        tracemalloc.stop()
        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_txt,
            final_text=final_txt,
            latency_seconds=lat,
            iterations=out_omni.iterations,
            metadata={"intent": intent, "router_lat_ms": router_lat_ms},
        )
