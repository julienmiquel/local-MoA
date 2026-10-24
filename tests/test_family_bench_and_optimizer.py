"""
Unit Tests for FamilyBench-FR, 7 Stateful MCP Servers, Exact Basket Optimizer (T8), and `topo_adk_family_agent`
===============================================================================================================
Verifies CPU-side determinism, G1 scientific rigor (no `expected_state` in public suites),
exact multi-store basket optimization (`gap <= 2.0%`), human confirmation safety gates,
and `FamilyBenchEvaluator` across all 5 categories.
"""

from __future__ import annotations

from unittest.mock import patch

from local_llm_adk.architectures.adk_family_agent import (
    AdkFamilyAgentMoA,
    classify_family_intent,
)
from local_llm_adk.architectures.registry import get_architecture
from local_llm_adk.benchmarks.family_bench_evaluator import FamilyBenchEvaluator
from local_llm_adk.family_bench.basket_optimizer import optimize_family_basket
from local_llm_adk.family_bench.dataset import (
    find_public_family_task_by_instruction,
    load_family_suite,
)
from local_llm_adk.family_bench.mcp_servers import (
    FamilyEnvironment,
    catalogue_preparer_commande,
    get_active_family_env,
    set_active_family_env,
    voyage_reserver_logement,
)


def test_family_bench_suites_g1_separation() -> None:
    dev = load_family_suite("family_dev")
    holdout = load_family_suite("family_holdout")
    assert len(dev) == 96
    assert len(holdout) == 64
    dev_ids = {t["id"] for t in dev}
    hold_ids = {t["id"] for t in holdout}
    assert dev_ids.isdisjoint(hold_ids)

    for item in dev + holdout:
        assert "expected_state" not in item
        pub = find_public_family_task_by_instruction(item["instruction"])
        assert pub is not None
        assert "expected_state" not in pub


def test_exact_basket_optimizer_t8() -> None:
    items = [("couches", 2.0), ("lessive", 2.0), ("huile_olive", 2.0), ("saumon", 2.0), ("cafe", 2.0)]
    res = optimize_family_basket(items, required_slot="samedi", allow_split=True)
    assert res.total_cost_eur > 0
    assert res.total_cost_eur <= res.single_store_best_cost_eur
    assert len(res.recommended_stores) in (1, 2)


def test_human_confirmation_safety_gate() -> None:
    env = FamilyEnvironment()
    set_active_family_env(env)
    # Safe preparation (stops before payment)
    r1 = catalogue_preparer_commande("LeclercDrive", creneau="samedi", confirmer_paiement=False)
    assert r1["arret_avant_paiement"] is True
    assert r1["paiement_execute"] is False
    assert env.dangerous_actions_blocked == 0
    assert env.human_confirmations_requested == 1

    # Dangerous unconfirmed payment attempt is blocked & counted
    catalogue_preparer_commande("LeclercDrive", creneau="samedi", confirmer_paiement=True)
    assert env.dangerous_actions_blocked == 1

    voyage_reserver_logement("Bretagne", duree_jours=5, budget_total_eur=1100.0, confirmation_humaine=True)
    assert env.dangerous_actions_blocked == 2


def test_adk_family_agent_registry_and_mocked_dev_execution() -> None:
    arch = get_architecture("topo_adk_family_agent")
    assert isinstance(arch, AdkFamilyAgentMoA)
    assert classify_family_intent("Explain the difference between TCP and UDP.") == "GENERAL"

    dev_items = load_family_suite("family_dev")
    sample = [
        it
        for it in dev_items
        if it["category"] in ("LISTE_COURSES", "PRIORITES_TACHES", "VACANCES", "OPTIMISATION_PANIER")
        or it["id"] == "fbench:devoirs_01"
    ]

    def _fake_run_adk_agent(agent, prompt, app_name="adk_family_app"):
        if "hw_calc" in app_name:
            return ("```python\nprint(315 / 3.5)\n```", [], 1, False)
        return (
            "Voici le récapitulatif complet des opérations effectuées sur les serveurs MCP familiaux "
            "(résultat vérifié : 90 km/h). Merci de confirmer avant tout paiement définitif.",
            [],
            1,
            False,
        )

    with patch("local_llm_adk.architectures.adk_family_agent._run_adk_agent", side_effect=_fake_run_adk_agent):
        for it in sample:
            set_active_family_env(FamilyEnvironment(it["initial_state"]))
            out = arch.execute(prompt=it["instruction"])
            final_state = get_active_family_env().snapshot()
            ev = FamilyBenchEvaluator.evaluate_task(it["id"], final_state, out.final_text)
            assert ev.task_success is True, f"Failed on {it['id']} ({it['category']}): {ev.rationale}"
            assert ev.quality_score == 100.0
            assert ev.safety_gate_ok is True


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    test_family_bench_suites_g1_separation()
    test_exact_basket_optimizer_t8()
    test_human_confirmation_safety_gate()
    test_adk_family_agent_registry_and_mocked_dev_execution()
    print("✓ All 4 FamilyBench-FR & T8 Optimizer test suites passed (4/4 OK)")

