"""
Architecture Registry: Dynamically loads and instantiates all 10 architectures from their configs.
-------------------------------------------------------------------------------------------------
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Type, Union

from local_llm_adk.architectures.base_architecture import BaseCollectiveArchitecture
from local_llm_adk.architectures.engines.declarative_moa_engine import DeclarativeMoAEngine
from local_llm_adk.architectures.credibility_weighted_elastic_moa import CredibilityWeightedElasticMoAArchitecture
from local_llm_adk.architectures.credibility_weighted_gemma_rag import CredibilityWeightedGemmaRAGArchitecture
from local_llm_adk.architectures.dag_voting_completeness_elastic_moa import DAGVotingCompletenessElasticMoAArchitecture
from local_llm_adk.architectures.dag_voting_elastic_moa import DAGVotingElasticMoAArchitecture
from local_llm_adk.architectures.dag_voting_english_prompts import DAGVotingEnglishPromptsArchitecture
from local_llm_adk.architectures.dag_voting_gemma_rag import DAGVotingGemmaRAGArchitecture
from local_llm_adk.architectures.dag_voting_lfm_proposer import DAGVotingLFMProposerArchitecture
from local_llm_adk.architectures.dag_voting_nitzan_paroush_gating import DAGVotingNitzanParoushGatingArchitecture
from local_llm_adk.architectures.elastic_moa_base import ElasticMoABaseArchitecture
from local_llm_adk.architectures.mono_gemma_rag_base import MonoGemmaRAGBaseArchitecture
from local_llm_adk.architectures.mono_gemma_raw_base import MonoGemmaRawBaseArchitecture
from local_llm_adk.architectures.cot_fast_path_router import CoTFastPathRouterArchitecture
from local_llm_adk.architectures.cot_multi_perspective_moa import CoTMultiPerspectiveMoAArchitecture
from local_llm_adk.architectures.cot_self_reflective_loop import CoTSelfReflectiveLoopArchitecture
from local_llm_adk.architectures.cot_speculative_scaffold_moa import CoTSpeculativeScaffoldMoAArchitecture
from local_llm_adk.architectures.frontier_contrast_moa import FrontierContrastMoAArchitecture
from local_llm_adk.architectures.frontier_got_backtrack import FrontierGoTBacktrackArchitecture
from local_llm_adk.architectures.frontier_memspec_moa import FrontierMemSpecMoAArchitecture
from local_llm_adk.architectures.frontier_specrouter_moa import FrontierSpecRouterMoAArchitecture
from local_llm_adk.architectures.master_credispec_complete import MasterCrediSpecCompleteArchitecture
from local_llm_adk.architectures.master_dynamic_adaptive_moa import MasterDynamicAdaptiveMoAArchitecture
from local_llm_adk.architectures.master_entropy_gated_speculative_hybrid import MasterEntropyGatedSpeculativeHybridArchitecture
from local_llm_adk.architectures.master_zero_cofailure_reflective_moa import MasterZeroCoFailureReflectiveMoAArchitecture
from local_llm_adk.architectures.nextgen_domain_calibrated_nitzan_paroush import NextGenDomainCalibratedNitzanParoushArchitecture
from local_llm_adk.architectures.nextgen_speculative_elastic_moa import NextGenSpeculativeElasticMoAArchitecture
from local_llm_adk.architectures.nextgen_subgraph_proof_memory import NextGenSubgraphProofMemoryArchitecture
from local_llm_adk.architectures.nextgen_tri_tier_entropy_router import NextGenTriTierEntropyRouterArchitecture
from local_llm_adk.architectures.self_moa_deepseek_r1 import SelfMoADeepSeekR1Architecture
from local_llm_adk.architectures.self_moa_gemma_base import SelfMoAGemmaBaseArchitecture
from local_llm_adk.architectures.self_moa_lfm_thinking import SelfMoALFMThinkingArchitecture
from local_llm_adk.architectures.ultimate_adversarial_self_correcting_swarm import UltimateAdversarialSelfCorrectingSwarmArchitecture
from local_llm_adk.architectures.ultimate_hybrid_dag_elastic_moa import UltimateHybridDAGElasticMoAArchitecture
from local_llm_adk.architectures.ultimate_speculative_draft_cascaded_moa import UltimateSpeculativeDraftCascadedMoAArchitecture
from local_llm_adk.architectures.topo_supreme_omega_m100_system3_v5 import TopoSupremeOmegaM100System3V5Architecture

from local_llm_adk.architectures.new_twenty_moa_architectures import (
    New01MicrosoftPhiDeliberationArchitecture,
    New02ThinkingQwQDeepSeekTrioArchitecture,
    New03NonGafamEuropeanAsianConsortiumArchitecture,
    New04GrokDistillFastDeliberatorArchitecture,
    New05DiffusionAutoregressiveHybridArchitecture,
    New06HyDEContextualCompressionMoAArchitecture,
    New07CodestralPolyglotSpeculativeArchitecture,
    New08MarcoO1FineGrainedCoTMoAArchitecture,
    New09Asymmetric32GBVRAMBudgetMoAArchitecture,
    New10CrossLingualEnglishPivotMoAArchitecture,
    New11AdversarialSkepticFalsificationMoAArchitecture,
    New12DeepSeekCoderV2PolyExpertArchitecture,
    New13WizardLMEvolInstructConsensusArchitecture,
    New14QwQ32BSovereignReasonerArchitecture,
    New15FalconSovereignHybridMoAArchitecture,
    New16DiffusionSpeculativeCascadedRepairArchitecture,
    New17HierarchicalParentChunkMoAArchitecture,
    New18ChainOfVerificationCoVeMoAArchitecture,
    New19TripleGrokPhiMistralArbitrageArchitecture,
    New20UltimateNextGenHeterogeneousSwarmArchitecture,
)
from local_llm_adk.architectures.titan_extreme_moa_engine import TitanExtremeMoAEngine
from local_llm_adk.architectures.dseb_option_a_fast_matrix_moa import DSEBOptionAFastMatrixMoA
from local_llm_adk.architectures.dseb_option_b_deep_auditor_moa import DSEBOptionBDeepAuditorMoA

# 10 Novel Co-Scientist Tournament Variation Architectures
from local_llm_adk.architectures.cosci_01_dgbs_swarm_moa import Cosci01DGBSSwarmMoA
from local_llm_adk.architectures.cosci_02_edb_empirical_probe_moa import Cosci02EDBEmpiricalProbeMoA
from local_llm_adk.architectures.cosci_03_seb_speculative_rollback_moa import Cosci03SEBSpeculativeRollbackMoA
from local_llm_adk.architectures.cosci_04_rsb_goal_tree_swarm_moa import Cosci04RSBGoalTreeSwarmMoA
from local_llm_adk.architectures.cosci_05_eab_vector_anchor_moa import Cosci05EABVectorAnchorMoA
from local_llm_adk.architectures.cosci_06_jtms_empirical_prober_moa import Cosci06JTMSEmpiricalProberMoA
from local_llm_adk.architectures.cosci_07_speculative_swarm_stack_moa import Cosci07SpeculativeSwarmStackMoA
from local_llm_adk.architectures.cosci_08_empirical_vector_anchor_moa import Cosci08EmpiricalVectorAnchorMoA
from local_llm_adk.architectures.cosci_09_jtms_vector_anchor_moa import Cosci09JTMSVectorAnchorMoA
from local_llm_adk.architectures.cosci_10_omni_epistemic_master_moa import Cosci10OmniEpistemicMasterMoA
from local_llm_adk.architectures.cosci_11_adaptive_category_hybrid_moa import Cosci11AdaptiveCategoryHybridMoA
from local_llm_adk.architectures.cosci_12_supreme_category_hybrid_moa import Cosci12SupremeCategoryHybridMoA
from local_llm_adk.architectures.cosci_13_omni_empirical_supreme_hybrid_moa import Cosci13OmniEmpiricalSupremeHybridMoA
from local_llm_adk.architectures.google_adk_supreme_moa import GoogleAdkSupremeCategoryHybridMoA
from local_llm_adk.architectures.hbg_tot_dialectical_tree_moa import HBGToTDialecticalTreeMoA
from local_llm_adk.architectures.cosci2_top10_architectures import (
    Cosci201DGEIDiffusionInfillMoA,
    Cosci202ALBSAsyncLatentSwarmMoA,
    Cosci203SDEDiffDataflowATMSMoA,
    Cosci204LDSLSagaLatticeMoA,
    Cosci205HLSSheafDiffusionMoA,
    Cosci206DGEIALBSHybridMoA,
    Cosci207SDESheafDiffLatticeMoA,
    Cosci208LDSLDGEITransInfillMoA,
    Cosci209ALBSHLSHyperSwarmMoA,
    Cosci210OmniSovereignSheafMasterMoA,
)
from local_llm_adk.architectures.topo_slm_nano_swarm_tri_tier_moa import TopoSLMNanoSwarmMoA
from local_llm_adk.architectures.google_adk_slm_nano_swarm_moa import GoogleAdkSLMNanoSwarmMoA
from local_llm_adk.architectures.dynamic_persona_moa import DynamicPersonaMoA
from local_llm_adk.architectures.fast_3b_cascade_moa import Fast3bCascadeMoA
from local_llm_adk.architectures.uspace_weighted_swarm_moa import USpaceWeightedSwarmMoA
from local_llm_adk.architectures.uspace_combinatorial_hybrid_moa import USpaceCombinatorialHybridMoA
from local_llm_adk.architectures.uspace_toolforge_hybrid_moa import USpaceToolForgeHybridMoA
from local_llm_adk.architectures.adk_parallel_forge_moa import ADKParallelForgeMoA
from local_llm_adk.architectures.adk_reference_moa import AdkReferenceMoA
from local_llm_adk.architectures.adk_family_agent import AdkFamilyAgentMoA
from local_llm_adk.architectures.lora_refusal_feedback_loop_moa import LoraRefusalFeedbackLoopMoA
from local_llm_adk.skillforge_moa.engine import SkillForgeMoA

CONFIGS_DIR = os.path.join(os.path.dirname(__file__), "configs")

ARCHITECTURE_CLASS_MAP: Dict[str, Type[BaseCollectiveArchitecture]] = {
    # LoRA Anti-Over-Refusal Feedback Loop MoA on Gemma 4 v10 (H-20261031-01)
    "topo_lora_refusal_feedback_loop_moa": LoraRefusalFeedbackLoopMoA,
    "lora_refusal_feedback_loop_moa": LoraRefusalFeedbackLoopMoA,
    "lora_refusal_loop": LoraRefusalFeedbackLoopMoA,
    # Google ADK 4-Slot Parallel Forge & Sandbox MoA (H-20261024-03)
    "topo_adk_parallel_forge_moa": ADKParallelForgeMoA,
    # SkillForge MoA : skills sur disque, ToolForge, JTMS, CoT/GoT, boucle de complétude (H-20261025-02)
    "topo_adk_skillforge_moa": SkillForgeMoA,
    "adk_skillforge_moa": SkillForgeMoA,
    "adk_parallel_forge_moa": ADKParallelForgeMoA,
    # U-Space Combinatorial Hybrid + On-the-Fly ToolForge Registry (H-20261021-03 / ADK)
    "topo_uspace_toolforge_hybrid": USpaceToolForgeHybridMoA,
    "topo_adk_uspace_toolforge_hybrid": USpaceToolForgeHybridMoA,
    "uspace_toolforge_hybrid": USpaceToolForgeHybridMoA,
    "adk_uspace_toolforge_hybrid": USpaceToolForgeHybridMoA,
    # v2 : portail U-Space sur tous les appels LLM + arrêt anticipé (2026-10-24)
    "topo_adk_uspace_toolforge_hybrid_v2": USpaceToolForgeHybridMoA,
    # Combinatorial Multi-Horizon U-Space Hybrid (H-20261021-02)
    "topo_uspace_combinatorial_hybrid": USpaceCombinatorialHybridMoA,
    "uspace_combinatorial_hybrid": USpaceCombinatorialHybridMoA,
    # Prior-Weighted U-Space TF-IDF Consensus Swarm (Nuit 7 / Holdout v2)
    "topo_uspace_weighted_swarm": USpaceWeightedSwarmMoA,
    "uspace_weighted_swarm": USpaceWeightedSwarmMoA,
    # Google ADK Reference Agent (F1/T9), Sandbox Tool T2 (F2/T2), Research Tool T1 (F2b/T1), U-Space Guard & Family Agent (F4/F6/F8)
    "topo_adk_gemma3n_e2": AdkReferenceMoA,
    "topo_adk_sandbox_t2": AdkReferenceMoA,
    "topo_adk_research_t1": AdkReferenceMoA,
    "topo_adk_uspace_guarded": AdkReferenceMoA,
    "topo_adk_family_agent": AdkFamilyAgentMoA,
    "adk_reference": AdkReferenceMoA,
    "adk_sandbox_t2": AdkReferenceMoA,
    "adk_research_t1": AdkReferenceMoA,
    "adk_uspace_guarded": AdkReferenceMoA,
    "adk_family_agent": AdkFamilyAgentMoA,
    # Unified Single-Entry Category Router & Fast3bCascadeMoA
    "topo_unified_7b_gemma3n_27b_router": Fast3bCascadeMoA,
    "topo_unified_7b_gemma3n_e2_router": Fast3bCascadeMoA,
    "topo_unified_7b_e2_router": Fast3bCascadeMoA,
    "topo_unified_v2_codefix_router": Fast3bCascadeMoA,
    "topo_unified_category_router": Fast3bCascadeMoA,
    "unified_category_router": Fast3bCascadeMoA,
    "topo_fast_3b_cascade": Fast3bCascadeMoA,
    # DynamicPersonaMoA (scaffold moa-architecture-builder)
    "topo_dynamic_persona_moa": DynamicPersonaMoA,
    # Official Google ADK SLM Nano Swarm MoA Engine (<4.5GB VRAM)
    "topo_google_adk_slm_nano_swarm_moa": GoogleAdkSLMNanoSwarmMoA,
    "google_adk_slm_nano_swarm": GoogleAdkSLMNanoSwarmMoA,
    "adk_slm_swarm": GoogleAdkSLMNanoSwarmMoA,
    # SLM Nano Swarm Tri-Tier MoA Engine (Frugal <4.5GB VRAM)
    "topo_slm_nano_swarm_tri_tier_moa": TopoSLMNanoSwarmMoA,
    "slm_nano_swarm": TopoSLMNanoSwarmMoA,
    "nano_swarm": TopoSLMNanoSwarmMoA,
    # Google ADK Supreme Category Champion MoA Engine (Generation 8.0 - Native Google ADK + JTMS + BB)
    "topo_google_adk_supreme_moa": GoogleAdkSupremeCategoryHybridMoA,
    "google_adk_supreme_moa": GoogleAdkSupremeCategoryHybridMoA,
    "adk_supreme_moa": GoogleAdkSupremeCategoryHybridMoA,
    # Google ADK Supreme Qwen 3.8 MoA Engine (Generation 8.5)
    "topo_google_adk_supreme_qwen38_moa": GoogleAdkSupremeCategoryHybridMoA,
    "google_adk_supreme_qwen38_moa": GoogleAdkSupremeCategoryHybridMoA,
    # Omni-Empirical Supreme Meta-Hybrid (Generation 8)
    "topo_cosci_13_omni_empirical_supreme_hybrid": Cosci13OmniEmpiricalSupremeHybridMoA,
    "cosci_13": Cosci13OmniEmpiricalSupremeHybridMoA,
    "omni_empirical_hybrid": Cosci13OmniEmpiricalSupremeHybridMoA,
    # Supreme Multi-Lingual Category Champion Hybrid Engine (Generation 7.5)
    "topo_cosci_12_supreme_category_hybrid": Cosci12SupremeCategoryHybridMoA,
    "cosci_12": Cosci12SupremeCategoryHybridMoA,
    "supreme_hybrid": Cosci12SupremeCategoryHybridMoA,
    # 10 Novel Generation-7 Co-Scientist Set 2 Architectures (Session 8668682542785660925)
    "topo_cosci2_01_dgei_diffusion_infill": Cosci201DGEIDiffusionInfillMoA,
    "topo_cosci2_02_albs_async_latent_swarm": Cosci202ALBSAsyncLatentSwarmMoA,
    "topo_cosci2_03_sde_diff_dataflow_atms": Cosci203SDEDiffDataflowATMSMoA,
    "topo_cosci2_04_ldsl_saga_lattice": Cosci204LDSLSagaLatticeMoA,
    "topo_cosci2_05_hls_sheaf_diffusion": Cosci205HLSSheafDiffusionMoA,
    "topo_cosci2_06_dgei_albs_hybrid": Cosci206DGEIALBSHybridMoA,
    "topo_cosci2_07_sde_sheaf_diff_lattice": Cosci207SDESheafDiffLatticeMoA,
    "topo_cosci2_08_ldsl_dgei_trans_infill": Cosci208LDSLDGEITransInfillMoA,
    "topo_cosci2_09_albs_hls_hyper_swarm": Cosci209ALBSHLSHyperSwarmMoA,
    "topo_cosci2_10_omni_sovereign_sheaf_master": Cosci210OmniSovereignSheafMasterMoA,
    "cosci2_01": Cosci201DGEIDiffusionInfillMoA,
    "cosci2_02": Cosci202ALBSAsyncLatentSwarmMoA,
    "cosci2_03": Cosci203SDEDiffDataflowATMSMoA,
    "cosci2_04": Cosci204LDSLSagaLatticeMoA,
    "cosci2_05": Cosci205HLSSheafDiffusionMoA,
    "cosci2_06": Cosci206DGEIALBSHybridMoA,
    "cosci2_07": Cosci207SDESheafDiffLatticeMoA,
    "cosci2_08": Cosci208LDSLDGEITransInfillMoA,
    "cosci2_09": Cosci209ALBSHLSHyperSwarmMoA,
    "cosci2_10": Cosci210OmniSovereignSheafMasterMoA,
    # Meta-Hybrid Adaptive Category Champion
    "topo_cosci_11_adaptive_category_hybrid": Cosci11AdaptiveCategoryHybridMoA,
    "cosci_11": Cosci11AdaptiveCategoryHybridMoA,
    "adaptive_hybrid": Cosci11AdaptiveCategoryHybridMoA,
    # Flagship H-BG-ToT (Hierarchical Blackboard-Gated Dialectical Tree of Thoughts)
    "topo_hbg_tot_dialectical_tree": HBGToTDialecticalTreeMoA,
    "hbg_tot": HBGToTDialecticalTreeMoA,
    # 10 Novel Co-Scientist Tournament Variation Architectures (Set 1)
    "topo_cosci_01_dgbs_swarm": Cosci01DGBSSwarmMoA,
    "topo_cosci_02_edb_empirical_probe": Cosci02EDBEmpiricalProbeMoA,
    "topo_cosci_03_seb_speculative_rollback": Cosci03SEBSpeculativeRollbackMoA,
    "topo_cosci_04_rsb_goal_tree_swarm": Cosci04RSBGoalTreeSwarmMoA,
    "topo_cosci_05_eab_vector_anchor": Cosci05EABVectorAnchorMoA,
    "topo_cosci_06_jtms_empirical_prober": Cosci06JTMSEmpiricalProberMoA,
    "topo_cosci_07_speculative_swarm_stack": Cosci07SpeculativeSwarmStackMoA,
    "topo_cosci_08_empirical_vector_anchor": Cosci08EmpiricalVectorAnchorMoA,
    "topo_cosci_09_jtms_vector_anchor": Cosci09JTMSVectorAnchorMoA,
    "topo_cosci_10_omni_epistemic_master": Cosci10OmniEpistemicMasterMoA,
    "cosci_01": Cosci01DGBSSwarmMoA,
    "cosci_02": Cosci02EDBEmpiricalProbeMoA,
    "cosci_03": Cosci03SEBSpeculativeRollbackMoA,
    "cosci_04": Cosci04RSBGoalTreeSwarmMoA,
    "cosci_05": Cosci05EABVectorAnchorMoA,
    "cosci_06": Cosci06JTMSEmpiricalProberMoA,
    "cosci_07": Cosci07SpeculativeSwarmStackMoA,
    "cosci_08": Cosci08EmpiricalVectorAnchorMoA,
    "cosci_09": Cosci09JTMSVectorAnchorMoA,
    "cosci_10": Cosci10OmniEpistemicMasterMoA,
    # DSEB Options A and B
    "topo_dseb_01_fast_matrix_moa": DSEBOptionAFastMatrixMoA,
    "topo_dseb_02_deep_auditor_moa": DSEBOptionBDeepAuditorMoA,
    "dseb_a": DSEBOptionAFastMatrixMoA,
    "dseb_b": DSEBOptionBDeepAuditorMoA,
    "topo_1_elastic_moa_base": ElasticMoABaseArchitecture,
    "topo_2_mono_gemma_rag_base": MonoGemmaRAGBaseArchitecture,
    "topo_3_credibility_weighted_elastic_moa": CredibilityWeightedElasticMoAArchitecture,
    "topo_4_credibility_weighted_gemma_rag": CredibilityWeightedGemmaRAGArchitecture,
    "topo_5_dag_intermediate_voting_elastic_moa": DAGVotingElasticMoAArchitecture,
    "topo_5a_dag_voting_with_completeness_loop": DAGVotingCompletenessElasticMoAArchitecture,
    "topo_5a_english_prompts": DAGVotingEnglishPromptsArchitecture,
    "topo_5a_with_lfm_thinking_proposer": DAGVotingLFMProposerArchitecture,
    "topo_5b_dag_voting_nitzan_paroush_semantic_gating": DAGVotingNitzanParoushGatingArchitecture,
    "topo_5b_dag_voting_nitzan_paroush_semantic_gating_en": DAGVotingNitzanParoushGatingArchitecture,  # gabarits EN neutres
    "topo_6_dag_intermediate_voting_gemma_rag": DAGVotingGemmaRAGArchitecture,
    "topo_7_self_moa_deepseek_r1": SelfMoADeepSeekR1Architecture,
    "topo_8_self_moa_lfm_thinking": SelfMoALFMThinkingArchitecture,
    "topo_9_self_moa_gemma_base": SelfMoAGemmaBaseArchitecture,
    "topo_10_mono_gemma_raw_base": MonoGemmaRawBaseArchitecture,
    "topo_ultimate_1_hybrid_dag_elastic_moa": UltimateHybridDAGElasticMoAArchitecture,
    "topo_ultimate_2_speculative_draft_cascaded_moa": UltimateSpeculativeDraftCascadedMoAArchitecture,
    "topo_ultimate_3_adversarial_self_correcting_swarm": UltimateAdversarialSelfCorrectingSwarmArchitecture,
    "topo_nextgen_1_speculative_elastic_moa": NextGenSpeculativeElasticMoAArchitecture,
    "topo_nextgen_2_domain_calibrated_nitzan_paroush": NextGenDomainCalibratedNitzanParoushArchitecture,
    "topo_nextgen_3_tri_tier_entropy_router": NextGenTriTierEntropyRouterArchitecture,
    "topo_nextgen_4_subgraph_proof_memory": NextGenSubgraphProofMemoryArchitecture,
    "topo_frontier_1_memspec_moa": FrontierMemSpecMoAArchitecture,
    "topo_frontier_2_specrouter_moa": FrontierSpecRouterMoAArchitecture,
    "topo_frontier_3_contrast_moa": FrontierContrastMoAArchitecture,
    "topo_frontier_4_got_backtrack": FrontierGoTBacktrackArchitecture,
    "topo_cot_1_multi_perspective_moa": CoTMultiPerspectiveMoAArchitecture,
    "topo_cot_2_speculative_scaffold_moa": CoTSpeculativeScaffoldMoAArchitecture,
    "topo_cot_3_self_reflective_cot_loop": CoTSelfReflectiveLoopArchitecture,
    "topo_cot_4_fast_path_cot_router": CoTFastPathRouterArchitecture,
    "topo_cot_4_fast_path_cot_router_en": CoTFastPathRouterArchitecture,  # gabarits EN neutres
    "topo_master_1_credispec_complete": MasterCrediSpecCompleteArchitecture,
    "topo_master_2_dynamic_adaptive_moa": MasterDynamicAdaptiveMoAArchitecture,
    "topo_master_3_zero_cofailure_reflective_moa": MasterZeroCoFailureReflectiveMoAArchitecture,
    "topo_master_4_entropy_gated_speculative_hybrid": MasterEntropyGatedSpeculativeHybridArchitecture,
    # 20 New Novel MoA Architectures
    "topo_new_01_microsoft_phi_deliberation": New01MicrosoftPhiDeliberationArchitecture,
    "topo_new_02_thinking_qwq_deepseek_trio": New02ThinkingQwQDeepSeekTrioArchitecture,
    "topo_new_03_non_gafam_european_asian_consortium": New03NonGafamEuropeanAsianConsortiumArchitecture,
    "topo_new_04_grok_distill_fast_deliberator": New04GrokDistillFastDeliberatorArchitecture,
    "topo_new_05_diffusion_autoregressive_hybrid": New05DiffusionAutoregressiveHybridArchitecture,
    "topo_new_06_hyde_contextual_compression_moa": New06HyDEContextualCompressionMoAArchitecture,
    "topo_new_07_codestral_polyglot_speculative": New07CodestralPolyglotSpeculativeArchitecture,
    "topo_new_08_marco_o1_finegrained_cot_moa": New08MarcoO1FineGrainedCoTMoAArchitecture,
    "topo_new_09_asymmetric_32gb_vram_budget_moa": New09Asymmetric32GBVRAMBudgetMoAArchitecture,
    "topo_new_10_cross_lingual_english_pivot_moa": New10CrossLingualEnglishPivotMoAArchitecture,
    "topo_new_11_adversarial_skeptic_falsification_moa": New11AdversarialSkepticFalsificationMoAArchitecture,
    "topo_new_12_deepseek_coder_v2_poly_expert": New12DeepSeekCoderV2PolyExpertArchitecture,
    "topo_new_13_wizardlm_evol_instruct_consensus": New13WizardLMEvolInstructConsensusArchitecture,
    "topo_new_14_qwq_32b_sovereign_reasoner": New14QwQ32BSovereignReasonerArchitecture,
    "topo_new_15_falcon_sovereign_hybrid_moa": New15FalconSovereignHybridMoAArchitecture,
    "topo_new_16_diffusion_speculative_cascaded_repair": New16DiffusionSpeculativeCascadedRepairArchitecture,
    "topo_new_17_hierarchical_parent_chunk_moa": New17HierarchicalParentChunkMoAArchitecture,
    "topo_new_18_chain_of_verification_cove_moa": New18ChainOfVerificationCoVeMoAArchitecture,
    "topo_new_19_triple_grok_phi_mistral_arbitrage": New19TripleGrokPhiMistralArbitrageArchitecture,
    "topo_new_20_ultimate_nextgen_heterogeneous_swarm": New20UltimateNextGenHeterogeneousSwarmArchitecture,
    # Flagship Titan Extreme Architectures (Surpassing Claude Mythos & Microsoft SOL + Tool Use + 10M In / 1M Out)
    "topo_titan_01_mythos_sol_crusher_extreme_moa": TitanExtremeMoAEngine,
    "topo_titan_02_tool_augmented_ultra_long_moa": TitanExtremeMoAEngine,
    "topo_supreme_omega_m100_system3_v5": TopoSupremeOmegaM100System3V5Architecture,
}

# Alias courts → tag canonique (celui qui possède `configs/<tag>.json`).
# Sans cette table, les alias sans JSON tombaient dans le fuzzy match de get_architecture() :
# échec (« not found » / ambiguïté) ou, pire, mauvaise architecture (`supreme_hybrid` chargeait cosci_13).
ARCHITECTURE_ALIASES: Dict[str, str] = {
    "lora_refusal_feedback_loop_moa": "topo_lora_refusal_feedback_loop_moa",
    "lora_refusal_loop": "topo_lora_refusal_feedback_loop_moa",
    "adk_parallel_forge_moa": "topo_adk_parallel_forge_moa",
    "adk_skillforge_moa": "topo_adk_skillforge_moa",
    "adk_family_agent": "topo_adk_family_agent",
    "uspace_toolforge_hybrid": "topo_uspace_toolforge_hybrid",
    "adk_uspace_toolforge_hybrid": "topo_adk_uspace_toolforge_hybrid",
    "uspace_combinatorial_hybrid": "topo_uspace_combinatorial_hybrid",
    "uspace_weighted_swarm": "topo_uspace_weighted_swarm",
    "adk_reference": "topo_adk_gemma3n_e2",
    "adk_sandbox_t2": "topo_adk_sandbox_t2",
    "adk_research_t1": "topo_adk_research_t1",
    "adk_uspace_guarded": "topo_adk_uspace_guarded",
    "unified_category_router": "topo_unified_category_router",
    "TopoSupremeOmega_M100_System3_v5": "topo_supreme_omega_m100_system3_v5",
    "omega_v5": "topo_supreme_omega_m100_system3_v5",
    "m100_champion": "topo_supreme_omega_m100_system3_v5",
    "google_adk_slm_nano_swarm": "topo_google_adk_slm_nano_swarm_moa",
    "adk_slm_swarm": "topo_google_adk_slm_nano_swarm_moa",
    "slm_nano_swarm": "topo_slm_nano_swarm_tri_tier_moa",
    "nano_swarm": "topo_slm_nano_swarm_tri_tier_moa",
    "google_adk_supreme_moa": "topo_google_adk_supreme_moa",
    "adk_supreme_moa": "topo_google_adk_supreme_moa",
    "google_adk_supreme_qwen38_moa": "topo_google_adk_supreme_qwen38_moa",
    "cosci_13": "topo_cosci_13_omni_empirical_supreme_hybrid",
    "omni_empirical_hybrid": "topo_cosci_13_omni_empirical_supreme_hybrid",
    "cosci_12": "topo_cosci_12_supreme_category_hybrid",
    "supreme_hybrid": "topo_cosci_12_supreme_category_hybrid",
    "cosci2_01": "topo_cosci2_01_dgei_diffusion_infill",
    "cosci2_02": "topo_cosci2_02_albs_async_latent_swarm",
    "cosci2_03": "topo_cosci2_03_sde_diff_dataflow_atms",
    "cosci2_04": "topo_cosci2_04_ldsl_saga_lattice",
    "cosci2_05": "topo_cosci2_05_hls_sheaf_diffusion",
    "cosci2_06": "topo_cosci2_06_dgei_albs_hybrid",
    "cosci2_07": "topo_cosci2_07_sde_sheaf_diff_lattice",
    "cosci2_08": "topo_cosci2_08_ldsl_dgei_trans_infill",
    "cosci2_09": "topo_cosci2_09_albs_hls_hyper_swarm",
    "cosci2_10": "topo_cosci2_10_omni_sovereign_sheaf_master",
    "cosci_11": "topo_cosci_11_adaptive_category_hybrid",
    "adaptive_hybrid": "topo_cosci_11_adaptive_category_hybrid",
    "hbg_tot": "topo_hbg_tot_dialectical_tree",
    "cosci_01": "topo_cosci_01_dgbs_swarm",
    "cosci_02": "topo_cosci_02_edb_empirical_probe",
    "cosci_03": "topo_cosci_03_seb_speculative_rollback",
    "cosci_04": "topo_cosci_04_rsb_goal_tree_swarm",
    "cosci_05": "topo_cosci_05_eab_vector_anchor",
    "cosci_06": "topo_cosci_06_jtms_empirical_prober",
    "cosci_07": "topo_cosci_07_speculative_swarm_stack",
    "cosci_08": "topo_cosci_08_empirical_vector_anchor",
    "cosci_09": "topo_cosci_09_jtms_vector_anchor",
    "cosci_10": "topo_cosci_10_omni_epistemic_master",
    "dseb_a": "topo_dseb_01_fast_matrix_moa",
    "dseb_b": "topo_dseb_02_deep_auditor_moa",
}


def resolve_architecture_alias(tag: str) -> str:
    """Retourne le tag canonique d'un alias (ou le tag inchangé)."""
    return ARCHITECTURE_ALIASES.get(tag, tag)


def list_available_moa_ids(config_dir: Optional[str] = None) -> List[str]:
    """Returns a sorted list of all available MoA architecture IDs in the repo."""
    base_dir = config_dir or CONFIGS_DIR
    if not os.path.exists(base_dir):
        return []
    files = [f for f in os.listdir(base_dir) if f.endswith(".json")]
    return sorted([os.path.splitext(f)[0] for f in files])


def list_available_moa_architectures(config_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """Returns detailed metadata (tag, name, category, file path) for all available MoA architectures."""
    base_dir = config_dir or CONFIGS_DIR
    if not os.path.exists(base_dir):
        return []
    results = []
    for f in sorted(os.listdir(base_dir)):
        if f.endswith(".json"):
            path = os.path.join(base_dir, f)
            tag = os.path.splitext(f)[0]
            try:
                with open(path, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                results.append({
                    "architecture_tag": data.get("architecture_tag", tag),
                    "architecture_name": data.get("architecture_name", tag),
                    "category_type": data.get("category_type", "Declarative"),
                    "config_path": path,
                    "is_class_mapped": tag in ARCHITECTURE_CLASS_MAP,
                })
            except Exception:
                results.append({
                    "architecture_tag": tag,
                    "architecture_name": tag,
                    "category_type": "Unknown",
                    "config_path": path,
                    "is_class_mapped": tag in ARCHITECTURE_CLASS_MAP,
                })
    return results


def get_architecture(
    moa_id_or_config: Union[str, Dict[str, Any], BaseCollectiveArchitecture],
    config_dir: Optional[str] = None,
) -> BaseCollectiveArchitecture:
    """
    Instantiates an MoA architecture from:
      1. An existing BaseCollectiveArchitecture instance
      2. A dict configuration
      3. An MoA ID (e.g. 'topo_1_elastic_moa_base', 'topo_adv_01_mcts_speculative_reasoning')
      4. A JSON config file path (e.g. 'path/to/topo.json')
      5. A URI string ('moa:topo_1_elastic_moa_base', 'local:moa/topo_1_elastic_moa_base')
    """
    if isinstance(moa_id_or_config, BaseCollectiveArchitecture):
        return moa_id_or_config

    base_dir = config_dir or CONFIGS_DIR

    # Dict in-memory config
    if isinstance(moa_id_or_config, dict):
        cfg_dict = moa_id_or_config
        tag = cfg_dict.get("architecture_tag", "custom_moa")
        if tag in ARCHITECTURE_CLASS_MAP:
            return ARCHITECTURE_CLASS_MAP[tag](config_path=cfg_dict)
        elif "titan" in tag.lower():
            return TitanExtremeMoAEngine(config_path=cfg_dict)
        else:
            return DeclarativeMoAEngine(config_path=cfg_dict)

    if not isinstance(moa_id_or_config, str):
        raise TypeError(
            f"Expected str, dict, or BaseCollectiveArchitecture, got {type(moa_id_or_config).__name__}"
        )

    raw_id = moa_id_or_config.strip()

    # Strip prefixes
    clean_id = raw_id
    prefixes = [
        "local:ollama/moa:", "local:ollama/moa/", "ollama:moa:", "ollama:moa/",
        "local:moa/", "local:moa:", "moa:", "local:ollama/", "ollama:", "local:",
    ]
    for p in prefixes:
        if clean_id.startswith(p):
            clean_id = clean_id[len(p):]
            break

    # 0. Alias court → tag canonique (doit précéder le fuzzy match, qui est ambigu pour les alias)
    _alias_key = clean_id[:-5] if clean_id.endswith(".json") else clean_id
    if _alias_key in ARCHITECTURE_ALIASES:
        clean_id = ARCHITECTURE_ALIASES[_alias_key]

    # 1. Direct file path
    candidate_paths = [
        clean_id,
        os.path.abspath(clean_id),
        os.path.join(base_dir, clean_id),
        os.path.join(base_dir, f"{clean_id}.json" if not clean_id.endswith(".json") else clean_id),
    ]
    found_file = None
    for cp in candidate_paths:
        if os.path.isfile(cp):
            found_file = os.path.abspath(cp)
            break

    if found_file:
        try:
            with open(found_file, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            tag = cfg.get("architecture_tag", os.path.splitext(os.path.basename(found_file))[0])
        except Exception:
            tag = os.path.splitext(os.path.basename(found_file))[0]

        if tag in ARCHITECTURE_CLASS_MAP:
            return ARCHITECTURE_CLASS_MAP[tag](config_path=found_file)
        elif "titan" in tag.lower() or "titan" in os.path.basename(found_file).lower():
            return TitanExtremeMoAEngine(config_path=found_file)
        else:
            return DeclarativeMoAEngine(config_path=found_file)

    # 2. Tag lookup in ARCHITECTURE_CLASS_MAP
    tag = clean_id.replace(".json", "")
    if tag in ARCHITECTURE_CLASS_MAP:
        cfg_file = os.path.join(base_dir, f"{tag}.json")
        if os.path.exists(cfg_file):
            return ARCHITECTURE_CLASS_MAP[tag](config_path=cfg_file)

    # 3. Exact stem lookup in configs dir
    available_files = [f for f in os.listdir(base_dir) if f.endswith(".json")] if os.path.exists(base_dir) else []
    stem_map = {os.path.splitext(f)[0]: f for f in available_files}

    if tag in stem_map:
        cfg_file = os.path.join(base_dir, stem_map[tag])
        if tag in ARCHITECTURE_CLASS_MAP:
            return ARCHITECTURE_CLASS_MAP[tag](config_path=cfg_file)
        elif "titan" in tag.lower():
            return TitanExtremeMoAEngine(config_path=cfg_file)
        else:
            return DeclarativeMoAEngine(config_path=cfg_file)

    # 4. Partial / fuzzy match in configs dir (e.g. "adv_01", "titan_01", "topo_1")
    matches = [s for s in stem_map.keys() if tag.lower() == s.lower() or tag.lower() in s.lower() or s.lower().startswith(tag.lower())]
    if len(matches) == 1:
        matched_stem = matches[0]
        cfg_file = os.path.join(base_dir, stem_map[matched_stem])
        if matched_stem in ARCHITECTURE_CLASS_MAP:
            return ARCHITECTURE_CLASS_MAP[matched_stem](config_path=cfg_file)
        elif "titan" in matched_stem.lower():
            return TitanExtremeMoAEngine(config_path=cfg_file)
        else:
            return DeclarativeMoAEngine(config_path=cfg_file)

    available_ids = sorted(list(stem_map.keys()))
    sample_ids = ", ".join(available_ids[:6])
    raise ValueError(
        f"MoA architecture '{moa_id_or_config}' not found. "
        f"Available ({len(available_ids)} total in repo): {sample_ids}, ... "
        f"Use list_available_moa_ids() to inspect all available IDs."
    )


def get_moa_config(moa_id_or_path: str, config_dir: Optional[str] = None) -> Dict[str, Any]:
    """Loads and returns the raw JSON configuration dict for a given MoA ID or file path."""
    arch = get_architecture(moa_id_or_path, config_dir=config_dir)
    return arch.config


def load_all_architectures(config_dir: Optional[str] = None) -> List[BaseCollectiveArchitecture]:
    """Instantiates and returns all registered and available MoA architectures from the configs directory."""
    base_dir = config_dir or CONFIGS_DIR
    instances = []
    # Load mapped classes first
    for tag, arch_cls in ARCHITECTURE_CLASS_MAP.items():
        if tag in ARCHITECTURE_ALIASES:
            continue  # alias : déjà instancié via son tag canonique
        cfg_file = os.path.join(base_dir, f"{tag}.json")
        if os.path.exists(cfg_file):
            instances.append(arch_cls(config_path=cfg_file))
        else:
            raise FileNotFoundError(f"Missing configuration file for architecture: {cfg_file}")
    return instances
