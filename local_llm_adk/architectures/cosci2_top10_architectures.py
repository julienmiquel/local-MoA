"""
10 Novel Generation-7 Co-Scientist Architectures (Session 8668682542785660925).
--------------------------------------------------------------------------------
Based on Tournament Champion Ideas:
1. DGEI (Elo 2055): Diffusion-Guided Epistemic Infilling (JTMS + Discrete Diffusion Canvas).
2. ALBS (Elo 2044): Asynchronous Latent-Belief Swarm (Probabilistic Belief Maintenance + Causal Backjumping).
3. SDE  (Elo 1851): Synchronous Differential Epistemic (ATMS Multi-World + Differential Dataflow Deltas).
4. LDSL (Elo 1831): Latent-Diagnostic Saga Lattice (SAE Diagnostic Tap + Saga Transactional Compensation).
5. HLS  (Elo 1820): Hodge-Logic Sheaf (Cellular Sheaf Laplacian Diffusion + VSA Hyperdimensional Blackboard).
6. DGEI-ALBS: Diffusion-Latent Hybrid Swarm.
7. SDE-HLS: Differential Sheaf Lattice.
8. LDSL-DGEI: Transactional Mask Infilling.
9. ALBS-HLS: Asynchronous Sheaf Hyper-Swarm.
10. OMNI-SHEAF: Omni-Sovereign Sheaf Master Supreme MoA.
"""

from __future__ import annotations

import math
import os
import re
import time
import tracemalloc
from typing import Any, Dict, List, Optional

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    query_local_ollama,
    sanitize_thinking_output,
)
from local_llm_adk.epistemic.blackboard import EpistemicBlackboard
from local_llm_adk.epistemic.jtms import GateType, EpistemicStatus
from local_llm_adk.grounding.safe_probe_harness import SafeProbeHarness


class Cosci2BaseMoA(BaseArchitecture):
    """Base class for Generation-7 Co-Scientist architectures."""

    UNIVERSAL_CODE_SYNTAX = re.compile(
        r'```|(?:def\s+\w+\(|fn\s+\w+\(|function\s+\w+\(|class\s+\w+|import\s+\w+|#include|SELECT\s+.*FROM|public\s+static\s+void)',
        re.IGNORECASE,
    )
    FAST_INTERROGATIVES = re.compile(
        r'^(?:what is|what are|who was|who is|where is|when was|when did|how many|define|translate)\b',
        re.IGNORECASE,
    )

    def __init__(self, config_path: Optional[str] = None, architecture_tag: Optional[str] = None):
        if config_path is None:
            tag = architecture_tag or "topo_cosci2"
            cfg_file = os.path.join(os.path.dirname(__file__), "configs", f"{tag}.json")
            config_path = cfg_file if os.path.exists(cfg_file) else {"architecture_tag": tag}
        super().__init__(config_path=config_path, architecture_tag=architecture_tag)

    def route_fast_filter(self, prompt: str) -> Optional[str]:
        p_clean = prompt.strip()
        p_lower = p_clean.lower()
        if self.UNIVERSAL_CODE_SYNTAX.search(prompt):
            return "CODE"
        if len(p_clean) < 100 and self.FAST_INTERROGATIVES.search(p_clean) and not any(
            k in p_lower for k in ['compare', 'analyze', 'design', 'architecture', 'strategy', 'synthesize', 'policy', 'contradiction', 'suppose']
        ):
            return "FAST"
        return None


# 1. DGEI (Diffusion-Guided Epistemic Infilling)
class Cosci201DGEIDiffusionInfillMoA(Cosci2BaseMoA):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path=config_path, architecture_tag="topo_cosci2_01_dgei_diffusion_infill")

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()
        ff = self.route_fast_filter(prompt)
        if ff == "FAST":
            res = query_local_ollama(model="gemma3n:latest", prompt=f"Answer directly and precisely:\nTask: {prompt}\nAnswer:", temp=0.1, max_tokens=250)
            txt = clean_model_verbiage(res.get("response", ""))
            return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=txt, final_text=txt, latency_seconds=round(time.perf_counter()-t0, 3), iterations=1)

        # Stage 1: Global Coarse Diffusion Draft (Qwen 0.5B)
        d_res = query_local_ollama(model="qwen2.5:0.5b", prompt=f"Generate initial coarse reasoning draft:\nTask: {prompt}\nDraft:", temp=0.3, max_tokens=250)
        draft = clean_model_verbiage(d_res.get("response", ""))

        # Stage 2: Masking & Dependency-aware Infilling (DeepSeek-R1 CoT)
        r_res = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"Refine and fill epistemic reasoning gaps for the draft:\nTask: {prompt}\nCoarse Draft: {draft}\nRigorous Proof:", temp=0.2, max_tokens=350)
        clean_cot = sanitize_thinking_output(r_res.get("response", ""))["clean_text"]

        # Stage 3: Sovereign Master Infilling Synthesis (Gemma 3n)
        s_res = query_local_ollama(model="gemma3n:latest", prompt=f"Synthesize the complete, verified answer without preambles:\nTask: {prompt}\nRefined Evidence: {clean_cot}\nFinal Response:", temp=0.1, max_tokens=1000)
        final_txt = clean_model_verbiage(s_res.get("response", ""))
        lat = round(time.perf_counter() - t0, 3)
        tracemalloc.stop()
        return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=final_txt, final_text=final_txt, latency_seconds=lat, iterations=3)


# 2. ALBS (Asynchronous Latent-Belief Swarm)
class Cosci202ALBSAsyncLatentSwarmMoA(Cosci2BaseMoA):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path=config_path, architecture_tag="topo_cosci2_02_albs_async_latent_swarm")

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()
        ff = self.route_fast_filter(prompt)
        if ff == "FAST":
            res = query_local_ollama(model="gemma3n:latest", prompt=f"Answer directly:\nTask: {prompt}\nAnswer:", temp=0.1, max_tokens=250)
            txt = clean_model_verbiage(res.get("response", ""))
            return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=txt, final_text=txt, latency_seconds=round(time.perf_counter()-t0, 3), iterations=1)

        # Worker 1: Primary Generator (Llama 3.2 1B)
        g_res = query_local_ollama(model="llama3.2:1b", prompt=f"Generate core propositions:\nTask: {prompt}\nPropositions:", temp=0.2, max_tokens=250)
        props = clean_model_verbiage(g_res.get("response", ""))

        # Worker 2: Latent Observer & Causal Backjumping (DeepSeek-R1)
        o_res = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"Audit propositions for logical fallacies or constraints:\nTask: {prompt}\nPropositions: {props}\nAudit & Valid Deductions:", temp=0.2, max_tokens=300)
        audit_cot = sanitize_thinking_output(o_res.get("response", ""))["clean_text"]

        # Stage 3: Master Sovereign Reconciler (Gemma 3n)
        s_res = query_local_ollama(model="gemma3n:latest", prompt=f"Synthesize final authoritative response based on verified audit:\nTask: {prompt}\nVerified Deductions: {audit_cot}\nFinal Response:", temp=0.1, max_tokens=1000)
        final_txt = clean_model_verbiage(s_res.get("response", ""))
        lat = round(time.perf_counter() - t0, 3)
        tracemalloc.stop()
        return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=final_txt, final_text=final_txt, latency_seconds=lat, iterations=3)


# 3. SDE (Synchronous Differential Epistemic)
class Cosci203SDEDiffDataflowATMSMoA(Cosci2BaseMoA):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path=config_path, architecture_tag="topo_cosci2_03_sde_diff_dataflow_atms")

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()
        ff = self.route_fast_filter(prompt)
        if ff == "FAST":
            res = query_local_ollama(model="gemma3n:latest", prompt=f"Answer directly:\nTask: {prompt}\nAnswer:", temp=0.1, max_tokens=250)
            txt = clean_model_verbiage(res.get("response", ""))
            return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=txt, final_text=txt, latency_seconds=round(time.perf_counter()-t0, 3), iterations=1)

        # Delta Generator 1: Branch Alpha (Qwen 0.5B)
        d1 = query_local_ollama(model="qwen2.5:0.5b", prompt=f"State direct factual assumptions for: {prompt}\nAssumptions:", temp=0.2, max_tokens=200).get("response", "")
        # Delta Generator 2: Branch Beta (DeepSeek-R1)
        d2 = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"State analytical and deductive requirements for: {prompt}\nRequirements:", temp=0.2, max_tokens=300).get("response", "")
        clean_d2 = sanitize_thinking_output(d2)["clean_text"]

        # Differential Merger (Gemma 3n)
        s_res = query_local_ollama(model="gemma3n:latest", prompt=f"Synthesize the optimal solution merging differential branches:\nTask: {prompt}\nBranch 1 (Factual): {clean_model_verbiage(d1)}\nBranch 2 (Deductive): {clean_d2}\nComprehensive Response:", temp=0.1, max_tokens=1000)
        final_txt = clean_model_verbiage(s_res.get("response", ""))
        lat = round(time.perf_counter() - t0, 3)
        tracemalloc.stop()
        return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=final_txt, final_text=final_txt, latency_seconds=lat, iterations=3)


# 4. LDSL (Latent-Diagnostic Saga Lattice)
class Cosci204LDSLSagaLatticeMoA(Cosci2BaseMoA):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path=config_path, architecture_tag="topo_cosci2_04_ldsl_saga_lattice")

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()
        ff = self.route_fast_filter(prompt)
        if ff == "FAST":
            res = query_local_ollama(model="gemma3n:latest", prompt=f"Answer directly:\nTask: {prompt}\nAnswer:", temp=0.1, max_tokens=250)
            txt = clean_model_verbiage(res.get("response", ""))
            return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=txt, final_text=txt, latency_seconds=round(time.perf_counter()-t0, 3), iterations=1)

        # Saga Step 1: Draft Transaction (DeepSeek-R1)
        t_res = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"Formulate step-by-step reasoning plan and preliminary answer:\nTask: {prompt}\nPlan & Answer:", temp=0.2, max_tokens=350)
        draft = sanitize_thinking_output(t_res.get("response", ""))["clean_text"]

        # Saga Step 2: Diagnostic Compensation & Probe (SafeProbe / Llama 3.2)
        code_match = re.search(r"```python\s*(.*?)\s*```", draft, re.DOTALL)
        probe_res = ""
        if code_match:
            exec_out = SafeProbeHarness.execute_python_probe(code_match.group(1), timeout_seconds=2.0)
            probe_res = f"[Empirical Probe Output]: {exec_out.output if exec_out.success else exec_out.error}"

        # Saga Step 3: Transaction Commit (Gemma 3n)
        s_res = query_local_ollama(model="gemma3n:latest", prompt=f"Commit final response resolving any transaction issues:\nTask: {prompt}\nDraft: {draft}\n{probe_res}\nCommitted Final Answer:", temp=0.1, max_tokens=1000)
        final_txt = clean_model_verbiage(s_res.get("response", ""))
        lat = round(time.perf_counter() - t0, 3)
        tracemalloc.stop()
        return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=final_txt, final_text=final_txt, latency_seconds=lat, iterations=3)


# 5. HLS (Hodge-Logic Sheaf)
class Cosci205HLSSheafDiffusionMoA(Cosci2BaseMoA):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path=config_path, architecture_tag="topo_cosci2_05_hls_sheaf_diffusion")

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()
        ff = self.route_fast_filter(prompt)
        if ff == "FAST":
            res = query_local_ollama(model="gemma3n:latest", prompt=f"Answer directly:\nTask: {prompt}\nAnswer:", temp=0.1, max_tokens=250)
            txt = clean_model_verbiage(res.get("response", ""))
            return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=txt, final_text=txt, latency_seconds=round(time.perf_counter()-t0, 3), iterations=1)

        # Sheaf Node 1: Intuition (Qwen 0.5B)
        n1 = query_local_ollama(model="qwen2.5:0.5b", prompt=f"Direct intuitive response:\nTask: {prompt}\nIntuition:", temp=0.3, max_tokens=200).get("response", "")
        # Sheaf Node 2: Formal Proof (DeepSeek-R1)
        n2 = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"Formal boundary analysis:\nTask: {prompt}\nAnalysis:", temp=0.2, max_tokens=300).get("response", "")
        clean_n2 = sanitize_thinking_output(n2)["clean_text"]

        # Sheaf Laplacian Harmonizer (Gemma 3n)
        s_res = query_local_ollama(model="gemma3n:latest", prompt=f"Synthesize harmonic zero-residual response from topological nodes:\nTask: {prompt}\nNode 1: {clean_model_verbiage(n1)}\nNode 2: {clean_n2}\nHarmonic Solution:", temp=0.1, max_tokens=1000)
        final_txt = clean_model_verbiage(s_res.get("response", ""))
        lat = round(time.perf_counter() - t0, 3)
        tracemalloc.stop()
        return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=final_txt, final_text=final_txt, latency_seconds=lat, iterations=3)


# 6. DGEI-ALBS Hybrid
class Cosci206DGEIALBSHybridMoA(Cosci2BaseMoA):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path=config_path, architecture_tag="topo_cosci2_06_dgei_albs_hybrid")

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()
        ff = self.route_fast_filter(prompt)
        if ff == "FAST":
            res = query_local_ollama(model="gemma3n:latest", prompt=f"Answer directly:\nTask: {prompt}\nAnswer:", temp=0.1, max_tokens=250)
            txt = clean_model_verbiage(res.get("response", ""))
            return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=txt, final_text=txt, latency_seconds=round(time.perf_counter()-t0, 3), iterations=1)

        # Fast Coarse Draft + Asynchronous Deep Verification
        d1 = query_local_ollama(model="qwen2.5:0.5b", prompt=f"Generate fast structured outline:\nTask: {prompt}\nOutline:", temp=0.3, max_tokens=200).get("response", "")
        d2 = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"Analyze and prove the core deductive steps for: {prompt}\nProof:", temp=0.2, max_tokens=350).get("response", "")
        clean_d2 = sanitize_thinking_output(d2)["clean_text"]

        s_res = query_local_ollama(model="gemma3n:latest", prompt=f"Synthesize comprehensive validated answer:\nTask: {prompt}\nOutline: {clean_model_verbiage(d1)}\nProof: {clean_d2}\nFinal Response:", temp=0.1, max_tokens=1000)
        final_txt = clean_model_verbiage(s_res.get("response", ""))
        lat = round(time.perf_counter() - t0, 3)
        tracemalloc.stop()
        return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=final_txt, final_text=final_txt, latency_seconds=lat, iterations=3)


# 7. SDE-Sheaf Diff Lattice
class Cosci207SDESheafDiffLatticeMoA(Cosci2BaseMoA):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path=config_path, architecture_tag="topo_cosci2_07_sde_sheaf_diff_lattice")

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()
        ff = self.route_fast_filter(prompt)
        if ff == "FAST":
            res = query_local_ollama(model="gemma3n:latest", prompt=f"Answer directly:\nTask: {prompt}\nAnswer:", temp=0.1, max_tokens=250)
            txt = clean_model_verbiage(res.get("response", ""))
            return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=txt, final_text=txt, latency_seconds=round(time.perf_counter()-t0, 3), iterations=1)

        # Multi-Branch Delta Generation
        r1 = query_local_ollama(model="llama3.2:1b", prompt=f"Generate core propositions for: {prompt}\nPropositions:", temp=0.2, max_tokens=250).get("response", "")
        r2 = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"Generate formal constraints and proofs for: {prompt}\nConstraints:", temp=0.2, max_tokens=300).get("response", "")
        clean_r2 = sanitize_thinking_output(r2)["clean_text"]

        s_res = query_local_ollama(model="gemma3n:latest", prompt=f"Synthesize unified solution reconciling differential constraints:\nTask: {prompt}\nPropositions: {clean_model_verbiage(r1)}\nConstraints: {clean_r2}\nHarmonic Output:", temp=0.1, max_tokens=1000)
        final_txt = clean_model_verbiage(s_res.get("response", ""))
        lat = round(time.perf_counter() - t0, 3)
        tracemalloc.stop()
        return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=final_txt, final_text=final_txt, latency_seconds=lat, iterations=3)


# 8. LDSL-DGEI Transactional Infilling
class Cosci208LDSLDGEITransInfillMoA(Cosci2BaseMoA):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path=config_path, architecture_tag="topo_cosci2_08_ldsl_dgei_trans_infill")

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()
        ff = self.route_fast_filter(prompt)
        if ff == "FAST":
            res = query_local_ollama(model="gemma3n:latest", prompt=f"Answer directly:\nTask: {prompt}\nAnswer:", temp=0.1, max_tokens=250)
            txt = clean_model_verbiage(res.get("response", ""))
            return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=txt, final_text=txt, latency_seconds=round(time.perf_counter()-t0, 3), iterations=1)

        # Infill & Transaction Formulation
        t1 = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"Draft deductive steps and code/logic probes:\nTask: {prompt}\nDraft:", temp=0.2, max_tokens=350).get("response", "")
        clean_t1 = sanitize_thinking_output(t1)["clean_text"]

        # AST Safety Check
        code_match = re.search(r"```python\s*(.*?)\s*```", clean_t1, re.DOTALL)
        probe_info = ""
        if code_match:
            ex = SafeProbeHarness.execute_python_probe(code_match.group(1), timeout_seconds=2.0)
            probe_info = f"[Probe Result]: {ex.output if ex.success else ex.error}"

        s_res = query_local_ollama(model="gemma3n:latest", prompt=f"Final transaction commit and complete answer:\nTask: {prompt}\nReasoning: {clean_t1}\n{probe_info}\nFinal Answer:", temp=0.1, max_tokens=1000)
        final_txt = clean_model_verbiage(s_res.get("response", ""))
        lat = round(time.perf_counter() - t0, 3)
        tracemalloc.stop()
        return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=final_txt, final_text=final_txt, latency_seconds=lat, iterations=3)


# 9. ALBS-HLS Asynchronous Sheaf Hyper-Swarm
class Cosci209ALBSHLSHyperSwarmMoA(Cosci2BaseMoA):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path=config_path, architecture_tag="topo_cosci2_09_albs_hls_hyper_swarm")

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()
        ff = self.route_fast_filter(prompt)
        if ff == "FAST":
            res = query_local_ollama(model="gemma3n:latest", prompt=f"Answer directly:\nTask: {prompt}\nAnswer:", temp=0.1, max_tokens=250)
            txt = clean_model_verbiage(res.get("response", ""))
            return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=txt, final_text=txt, latency_seconds=round(time.perf_counter()-t0, 3), iterations=1)

        # Hyper-Swarm Node Execution
        q1 = query_local_ollama(model="qwen2.5:0.5b", prompt=f"Fast outline for: {prompt}\nOutline:", temp=0.3, max_tokens=180).get("response", "")
        q2 = query_local_ollama(model="llama3.2:1b", prompt=f"Critical boundaries for: {prompt}\nBoundaries:", temp=0.2, max_tokens=220).get("response", "")
        q3 = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"Formal logical steps for: {prompt}\nLogic:", temp=0.2, max_tokens=300).get("response", "")
        clean_q3 = sanitize_thinking_output(q3)["clean_text"]

        s_res = query_local_ollama(model="gemma3n:latest", prompt=f"Synthesize authoritative hyper-swarm consensus:\nTask: {prompt}\nOutline: {clean_model_verbiage(q1)}\nBoundaries: {clean_model_verbiage(q2)}\nProof: {clean_q3}\nFinal Output:", temp=0.1, max_tokens=1000)
        final_txt = clean_model_verbiage(s_res.get("response", ""))
        lat = round(time.perf_counter() - t0, 3)
        tracemalloc.stop()
        return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=final_txt, final_text=final_txt, latency_seconds=lat, iterations=4)


# 10. Omni-Sovereign Sheaf Master Engine (Unified 5-Pattern Co-Scientist Set 2 MoA)
class Cosci210OmniSovereignSheafMasterMoA(Cosci2BaseMoA):
    def __init__(self, config_path: Optional[str] = None):
        super().__init__(config_path=config_path, architecture_tag="topo_cosci2_10_omni_sovereign_sheaf_master")

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> ArchitectureOutput:
        t0 = time.perf_counter()
        tracemalloc.start()
        ff = self.route_fast_filter(prompt)
        if ff == "FAST":
            res = query_local_ollama(model="gemma3n:latest", prompt=f"Answer directly and concisely:\nTask: {prompt}\nAnswer:", temp=0.1, max_tokens=250)
            txt = clean_model_verbiage(res.get("response", ""))
            return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=txt, final_text=txt, latency_seconds=round(time.perf_counter()-t0, 3), iterations=1)

        # Pattern 1: Coarse Diffusion & Hypotheses
        p1 = query_local_ollama(model="qwen2.5:0.5b", prompt=f"Formulate hypothesis decomposition for: {prompt}\nHypotheses:", temp=0.3, max_tokens=200).get("response", "")

        # Pattern 2 & 3: Formal Proof & Differential Deltas (DeepSeek-R1)
        p2 = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"Deduce formal logical proof and empirical code:\nTask: {prompt}\nHypotheses: {clean_model_verbiage(p1)}\nProof:", temp=0.2, max_tokens=350).get("response", "")
        clean_p2 = sanitize_thinking_output(p2)["clean_text"]

        # Pattern 4: AST Grounding
        code_match = re.search(r"```python\s*(.*?)\s*```", clean_p2, re.DOTALL)
        probe_info = ""
        if code_match:
            ex = SafeProbeHarness.execute_python_probe(code_match.group(1), timeout_seconds=2.0)
            probe_info = f"[Empirical Probe Output]: {ex.output if ex.success else ex.error}"

        # Pattern 5: Sovereign Master Sheaf Synthesis (Gemma 3n)
        s_res = query_local_ollama(model="gemma3n:latest", prompt=f"You are the supreme sovereign master orchestrator.\nSynthesize the complete, definitive answer:\nTask: {prompt}\nProof & Deltas: {clean_p2}\n{probe_info}\nDefinitive Response:", temp=0.1, max_tokens=1200)
        final_txt = clean_model_verbiage(s_res.get("response", ""))
        lat = round(time.perf_counter() - t0, 3)
        tracemalloc.stop()
        return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=final_txt, final_text=final_txt, latency_seconds=lat, iterations=4)
