"""
Official `TopoOmegaRSI_v2`, `TopoChronosOmegaRSI_v3` & `TopoDreamSystem3RSI_v4` Unified Architecture Module
-----------------------------------------------------------------------------------------------------------
Integrates:
1. The 6 Hill-Climbing-validated Google ADK (`google.adk` v2.7+) properties (`ADK_P1`..`ADK_P6`).
2. The 5 Long-Horizon & Ultra-Long-Form (10k–100k tokens) pillars of `TopoChronosRSI_v3` (Ψ₃ — Elo 2,428.5).
3. The System-3 (Dream) Meta-Agent & 9-Step Closed-Loop RSI Engine (`TopoDreamSystem3RSI_v4` — Δ₄ — Elo 2,514.2):
   - Step 1: RACCS Adversarial Regret Curriculum Batch Execution
   - Step 2: Meta-Level Execution Trace Telemetry (`ExecutionTrace`)
   - Step 3: Minimal Counterfactual T' & Competence Boundary (`MinimalCounterfactual`)
   - Step 4: Monte Carlo Shapley Attribution over Active Genome Components
   - Step 5: Multi-Variant Proposer Mutation (N in [5..20] variants per component)
   - Step 6: Differential Truth-Maintenance Genome Graph (`DTMGGGraph`) Impact Cone & Obligation
   - Step 7: Tri-Harness Verification Gauntlet (AST + Python Sandbox + JTMS Propagation) & Pareto Evaluation
   - Step 8: Synthesis Arbiter (Strict Pareto Dominance) & JTMS Tombstone (`JTMSTombstone`) on No-Commit
   - Step 9: Genome Commit, DTMGG Justification & SHA-256 Cryptographic Merkle Journal (`CryptographicCommitEntry`)
"""

from run_hill_climbing_omega_adk_v2 import (
    ADK_Prop1_DPRDT_BeforeModelCallback,
    ADK_Prop2_FGNN_SequentialPushout,
    ADK_Prop3_CMCT_LoopEscalate,
    ADK_Prop4_ORSR_PolymorphicFunctionTool,
    ADK_Prop5_RFNO_GeodesicCallbackState,
    ADK_Prop6_HSAGA_VersionedArtifactService,
    OmegaLocalMetalLlm,
    TopoOmegaADK_v2,
    universal_kepler_euclid_operator,
)
from run_hill_climbing_chronos_omega_v3 import (
    ChronosEpistemicSpine,
    Chronos_Var1_HJTMSSpine,
    Chronos_Var2_DADAGSplice,
    Chronos_Var3_THCABisection,
    Chronos_Var4_PKVCEvict,
    Chronos_Var5_CHBGToT_DPP,
    DeterminantalPointProcessRepulsor,
    DocumentDOMAssembler,
    SelectiveAttentionalKVEvictor,
    TemporalHierarchicalCreditAssigner,
    TopoChronosOmegaRSI_v3,
)
from run_hill_climbing_system3_dream_rsi_v4 import (
    CandidateVariant,
    CryptographicCommitEntry,
    DTMGGGraph,
    DTMGGImpactObligation,
    ExecutionTrace,
    GauntletEvaluation,
    JTMSTombstone,
    MinimalCounterfactual,
    System3DreamMetaAgent,
    TopoDreamSystem3RSI_v4,
)

# Alias top-level architectures
TopoOmegaRSI_v2 = TopoChronosOmegaRSI_v3
TopoChronosRSI_v3 = TopoChronosOmegaRSI_v3

__all__ = [
    "TopoDreamSystem3RSI_v4",
    "System3DreamMetaAgent",
    "DTMGGGraph",
    "ExecutionTrace",
    "MinimalCounterfactual",
    "CandidateVariant",
    "DTMGGImpactObligation",
    "GauntletEvaluation",
    "JTMSTombstone",
    "CryptographicCommitEntry",
    "TopoOmegaRSI_v2",
    "TopoChronosRSI_v3",
    "TopoChronosOmegaRSI_v3",
    "TopoOmegaADK_v2",
    "OmegaLocalMetalLlm",
    "universal_kepler_euclid_operator",
    "ChronosEpistemicSpine",
    "DocumentDOMAssembler",
    "TemporalHierarchicalCreditAssigner",
    "SelectiveAttentionalKVEvictor",
    "DeterminantalPointProcessRepulsor",
]
