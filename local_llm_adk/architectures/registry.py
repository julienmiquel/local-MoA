"""
Architecture Registry: Dynamically loads and instantiates all 10 architectures from their configs.
-------------------------------------------------------------------------------------------------
"""

from __future__ import annotations

import os
from typing import Dict, List, Type

from local_llm_adk.architectures.base_architecture import BaseCollectiveArchitecture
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

CONFIGS_DIR = os.path.join(os.path.dirname(__file__), "configs")

ARCHITECTURE_CLASS_MAP: Dict[str, Type[BaseCollectiveArchitecture]] = {
    "topo_1_elastic_moa_base": ElasticMoABaseArchitecture,
    "topo_2_mono_gemma_rag_base": MonoGemmaRAGBaseArchitecture,
    "topo_3_credibility_weighted_elastic_moa": CredibilityWeightedElasticMoAArchitecture,
    "topo_4_credibility_weighted_gemma_rag": CredibilityWeightedGemmaRAGArchitecture,
    "topo_5_dag_intermediate_voting_elastic_moa": DAGVotingElasticMoAArchitecture,
    "topo_5a_dag_voting_with_completeness_loop": DAGVotingCompletenessElasticMoAArchitecture,
    "topo_5a_english_prompts": DAGVotingEnglishPromptsArchitecture,
    "topo_5a_with_lfm_thinking_proposer": DAGVotingLFMProposerArchitecture,
    "topo_5b_dag_voting_nitzan_paroush_semantic_gating": DAGVotingNitzanParoushGatingArchitecture,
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
}


def load_all_architectures() -> List[BaseCollectiveArchitecture]:
    """Instantiates and returns all registered architectures with their dedicated JSON configs."""
    instances = []
    for tag, arch_cls in ARCHITECTURE_CLASS_MAP.items():
        cfg_file = os.path.join(CONFIGS_DIR, f"{tag}.json")
        if os.path.exists(cfg_file):
            instances.append(arch_cls(config_path=cfg_file))
        else:
            raise FileNotFoundError(f"Missing configuration file for architecture: {cfg_file}")
    return instances
