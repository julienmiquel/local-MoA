"""
Unit Tests for Collective Agent Intelligence 5 Pillars.
-------------------------------------------------------
Verifies:
  1. MoA Layer, PairRanker, GenFuser & Agent Forest
  2. Condorcet Jury Theorem & Nitzan-Paroush Optimal Weighting
  3. Multi-Agent Debate & Divergent Thinking Prior
  4. FrugalGPT Cascade Routing, RouteLLM & Amdahl's Law Speedup
  5. Popularity Trap Detector & Minority Sentinel Protection
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.collective_agents import (
    AgentForest,
    AgentProposition,
    AgentVote,
    AmdahlLatencyCalculator,
    CandidateResponse,
    CondorcetJuryAggregator,
    DebateRole,
    DebateState,
    DebateTurn,
    DivergentThinkingPrior,
    FrugalCascadeRouter,
    GenFuser,
    MinoritySentinel,
    MoALayer,
    ModelTier,
    MultiAgentDebateEngine,
    NitzanParoushWeighter,
    PairRanker,
    PopularityTrapDetector,
    RouteLLMOptimizer,
)


class TestCollectiveAgentPillars(unittest.TestCase):

    # --- PILLAR 1: MOA & LLM-BLENDER ---
    def test_pillar1_pair_ranker_and_gen_fuser(self):
        c1 = CandidateResponse(
            agent_id="node_1",
            content="1. Modularité et micro-services.\n2. Ingestion asynchrone.\n3. Scalabilité horizontale.",
            confidence=0.85,
        )
        c2 = CandidateResponse(
            agent_id="node_2",
            content="Approche floue sans structure ni preuve formelle.",
            confidence=0.50,
        )
        c3 = CandidateResponse(
            agent_id="node_3",
            content="1. Accélération GPU Metal MPS.\n2. Optimisation des buffers I/O.\n3. Profiling OpenTelemetry continu.",
            confidence=0.90,
        )

        ranker = PairRanker()
        ranked = ranker.rank_candidates([c1, c2, c3])
        
        self.assertEqual(len(ranked), 3)
        # Node 1 and Node 3 should outrank the unstructured Node 2
        self.assertIn(ranked[0].agent_id, ["node_1", "node_3"])
        self.assertEqual(ranked[-1].agent_id, "node_2")

        fuser = GenFuser()
        fused = fuser.fuse(ranked, topic_title="Architecture Distribuée")
        self.assertIn("Synthèse Générative", fused)
        self.assertIn("node_1", fused)

    def test_pillar1_moa_layer_and_agent_forest(self):
        moa = MoALayer(layer_index=2, num_agents=3)
        c1 = CandidateResponse(agent_id="n1", content="Thèse A")
        c2 = CandidateResponse(agent_id="n2", content="Thèse B")
        prompt = moa.build_layer_prompt("Requête test", [c1, c2])
        self.assertIn("COUCHE MOA #2", prompt)

        gain_1 = AgentForest.compute_theoretical_gain(num_agents=1, base_single_agent_acc=0.60)
        gain_5 = AgentForest.compute_theoretical_gain(num_agents=5, base_single_agent_acc=0.60)
        self.assertEqual(gain_1, 0.60)
        self.assertGreater(gain_5, gain_1)

    # --- PILLAR 2: CONDORCET & SOCIAL CHOICE ---
    def test_pillar2_condorcet_jury_theorem(self):
        p = 0.70
        p_3 = CondorcetJuryAggregator.homogeneous_jury_probability(3, p)
        p_5 = CondorcetJuryAggregator.homogeneous_jury_probability(5, p)
        p_9 = CondorcetJuryAggregator.homogeneous_jury_probability(9, p)
        
        # As N increases with p > 0.5, P_N strictly increases towards 1
        self.assertGreater(p_3, p)
        self.assertGreater(p_5, p_3)
        self.assertGreater(p_9, p_5)

        # Heterogeneous competence
        hetero_p = CondorcetJuryAggregator.heterogeneous_jury_probability([0.65, 0.75, 0.85])
        self.assertGreater(hetero_p, 0.75)

    def test_pillar2_nitzan_paroush_optimal_weighting(self):
        weighter = NitzanParoushWeighter()
        w_low = weighter.compute_optimal_weight(0.55)
        w_high = weighter.compute_optimal_weight(0.95)
        self.assertGreater(w_high, w_low)

        votes = [
            AgentVote(agent_id="expert_1", decision=1, competence_p=0.95),
            AgentVote(agent_id="novice_2", decision=-1, competence_p=0.52),
            AgentVote(agent_id="novice_3", decision=-1, competence_p=0.52),
        ]
        res = weighter.aggregate_weighted_jury(votes)
        # Even though 2 novices voted -1, the single high-competence expert (+1) wins under Nitzan-Paroush
        self.assertEqual(res["decision"], 1)
        self.assertGreater(res["confidence"], 0.80)

    # --- PILLAR 3: DEBATE & DIVERGENT THINKING ---
    def test_pillar3_debate_engine_and_priors(self):
        prior = DivergentThinkingPrior.get_perspective_prompt("formal_mathematical")
        self.assertIn("POSTURE COGNITIVE DIVERGENTE", prior)
        self.assertIn("FORMAL_MATHEMATICAL", prior)

        engine = MultiAgentDebateEngine(max_rounds=3)
        state = DebateState(topic="Parallélisme vs Monolithisme")
        
        # Round 1 turn
        state.turns.append(
            DebateTurn(
                round_number=1,
                speaker_id="node_1",
                role=DebateRole.PROPONENT,
                thesis="Le parallélisme apporte l'indépendance des erreurs.",
            )
        )
        
        prompt_r2 = engine.format_round_prompt(state, "node_2", DebateRole.OPPONENT, "empirical_operational")
        self.assertIn("DÉBAT MULTI-AGENTS (Tour 1/3)", prompt_r2)
        self.assertIn("node_1", prompt_r2)

    # --- PILLAR 4: ROUTING, FRUGALGPT & AMDAHL ---
    def test_pillar4_frugal_router_and_pareto(self):
        router = FrugalCascadeRouter()
        
        # Simple query
        simple_res = router.route_query("Bonjour")
        self.assertEqual(simple_res.selected_tier.name, "local_nano_2b")
        self.assertFalse(simple_res.is_escalated)
        self.assertGreater(simple_res.cost_saving_pct, 50.0)

        # Highly complex formal theorem query
        complex_res = router.route_query(
            "Démontrer formellement la preuve asymptotique de convergence du théorème du jury de Condorcet avec matrice d'erreur et optimisation de Pareto."
        )
        self.assertTrue(complex_res.is_escalated)
        self.assertIn(complex_res.selected_tier.name, ["local_medium_4b_gemma3n", "local_dense_moe_26b"])

        # RouteLLM utility
        opt = RouteLLMOptimizer()
        t1 = ModelTier(name="fast", relative_cost=0.1, avg_latency_ms=300, base_accuracy=0.75)
        t2 = ModelTier(name="slow_heavy", relative_cost=1.0, avg_latency_ms=3000, base_accuracy=0.95)
        best = opt.select_best_pareto_tier([t1, t2])
        self.assertIsNotNone(best)

    def test_pillar4_amdahl_speedup(self):
        res = AmdahlLatencyCalculator.compare_sequential_vs_parallel_latency(
            single_call_latency_s=2.0, num_nodes=5, parallel_fraction=0.90
        )
        self.assertEqual(res["sequential_time_s"], 10.0)
        self.assertLess(res["parallel_time_s"], 4.0)
        self.assertGreater(res["speedup_factor"], 2.5)

    # --- PILLAR 5: SENTINEL & POPULARITY TRAP ---
    def test_pillar5_popularity_trap_detection(self):
        # 4 identical model family agents with low evidence agree
        props_trap = [
            AgentProposition(agent_id=f"n{i}", model_family="gemma", claim="Fausse affirmation populaire", stance=1, evidence_count=1)
            for i in range(4)
        ]
        rep = PopularityTrapDetector.analyze_diversity_and_correlation(props_trap)
        self.assertTrue(rep.is_trap_detected)
        self.assertIn("POPULARITY TRAP", rep.warning_message)

        # Heterogeneous family with rich evidence
        props_clean = [
            AgentProposition(agent_id="n1", model_family="gemma", claim="Thèse étayée", stance=1, evidence_count=3),
            AgentProposition(agent_id="n2", model_family="llama", claim="Thèse étayée", stance=1, evidence_count=4),
            AgentProposition(agent_id="n3", model_family="mistral", claim="Thèse étayée", stance=1, evidence_count=3),
        ]
        rep_clean = PopularityTrapDetector.analyze_diversity_and_correlation(props_clean)
        self.assertFalse(rep_clean.is_trap_detected)

    def test_pillar5_minority_sentinel_protection(self):
        sentinel = MinoritySentinel()
        
        # 3 superficial positive votes vs 1 rigorous negative vote with formal counter-example
        props = [
            AgentProposition(agent_id="n1", model_family="gemma", claim="Affirmation non prouvée", stance=1, evidence_count=1),
            AgentProposition(agent_id="n2", model_family="gemma", claim="Affirmation non prouvée", stance=1, evidence_count=1),
            AgentProposition(agent_id="n3", model_family="gemma", claim="Affirmation non prouvée", stance=1, evidence_count=1),
            AgentProposition(
                agent_id="sentinel_node",
                model_family="custom_formal",
                claim="Réfutation formelle avec contre-exemple mathématique vérifié.",
                stance=-1,
                evidence_count=5,
                has_counter_example=True,
                confidence=0.98,
            ),
        ]
        verdict = sentinel.arbitrate(props)
        # Minority Sentinel must protect the solitary formal proof against the 3 superficial votes
        self.assertTrue(verdict.is_minority_protected)
        self.assertEqual(verdict.sentinel_stance, -1)
        self.assertEqual(verdict.majority_stance, 1)
        self.assertIn("Réfutation formelle", verdict.selected_claim)


if __name__ == "__main__":
    unittest.main()
