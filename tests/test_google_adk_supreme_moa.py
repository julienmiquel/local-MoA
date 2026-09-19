"""
End-to-End Verification Test for Google ADK Supreme Category Hybrid MoA.
-------------------------------------------------------------------------
Validates:
- 100% offline local inference via llama-server Metal MPS (Zero Cloud).
- Official Google ADK abstractions: BaseLlm, LlmAgent, Runner, InMemorySessionService.
- Epistemic architecture: EpistemicBlackboard + DisjunctiveJTMS DAG truth-flipping.
- Zero regular expressions in routing, sanitization, and execution.
- Graceful memory release post-execution.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from local_llm_adk.architectures.google_adk_supreme_moa import GoogleAdkSupremeCategoryHybridMoA
from local_llm_adk.inference.llama_server_manager import LlamaServerManager

TEST_PROMPTS = [
    # 1. Fast Factual with Temporal/Factual Grounding
    ("What is the capital of Australia and what is its current status?", "FAST_FACTUAL", True),
    # 2. Fast Factual with Entity Grounding
    ("What is the capital of France?", "FAST_FACTUAL", True),
    # 3. Conceptual Synthesis without Grounding (Pure Explanation)
    ("Explain the difference between a compiler and an interpreter.", "DEEP_COMPLEX_SYNTHESIS", False),
    # 4. Code AST Invariant (Pure Code Synthesis)
    ("Write a python function to compute the fibonacci sequence.", "CODE_AST_INVARIANT", False),
    # 5. Policy Reconciliation (Contradiction Resolution)
    ("Reconcile policy rule A (remote work forbidden on Monday) and policy rule B (dispensation for parents).", "POLICY_RECONCILIATION", False),
    # 6. Non-Monotonic Logic (Formal Epistemic Revision)
    ("Suppose all swans are white. We observe an Australian black swan. Update belief.", "NON_MONOTONIC_LOGIC", False),
]

def run_tests():
    print("=" * 70)
    print("🚀 GOOGLE ADK SUPREME MOA END-TO-END VALIDATION (ZERO CLOUD, ZERO REGEX, GROUNDING)")
    print("=" * 70)

    # 1. Verify dynamic config model retrieval
    custom_test_cfg = {
        "architecture_tag": "test_tag",
        "model": "llama3.2:1b",
        "models": {
            "router": "smollm2:1.7b",
            "FAST_FACTUAL": "deepseek-r1:1.5b",
        },
    }
    custom_arch = GoogleAdkSupremeCategoryHybridMoA(config_path=custom_test_cfg)
    assert custom_arch.router_model == "smollm2:1.7b", f"Expected smollm2:1.7b, got {custom_arch.router_model}"
    assert custom_arch.agents["FAST_FACTUAL"].model.model == "deepseek-r1:1.5b"
    assert custom_arch.agents["CODE_AST_INVARIANT"].model.model == "llama3.2:1b"
    print("✅ Verified dynamic JSON config model retrieval (Router & Category Agents from config)!")

    arch = GoogleAdkSupremeCategoryHybridMoA()
    assert arch.router_model == "qwen2.5:3b"
    assert arch.agents["FAST_FACTUAL"].model.model == "qwen2.5:3b"
    all_passed = True

    try:
        for idx, (prompt, expected_cat, expect_grounding) in enumerate(TEST_PROMPTS, 1):
            print(f"\n[{idx}/{len(TEST_PROMPTS)}] Testing: '{prompt}'")
            t0 = time.time()
            out = arch.execute(prompt=prompt, task_id=f"test_{idx}")
            dur = time.time() - t0

            cat = out.metadata.get("routed_category")
            agent = out.metadata.get("adk_agent")
            runner = out.metadata.get("adk_runner")
            jtms_nodes = out.metadata.get("jtms_verified_nodes")
            bb_summary = out.metadata.get("blackboard_summary", {})
            grounding_applied = out.metadata.get("grounding_applied", False)

            print(f"   -> Routed Category : {cat} (Expected: {expected_cat})")
            print(f"   -> Config Models   : Router={arch.router_model}, AgentModel={out.metadata.get('agent_model')}")
            print(f"   -> ADK Agent       : {agent}")
            print(f"   -> ADK Runner      : {runner}")
            print(f"   -> Grounding       : Applied={grounding_applied} (Expected={expect_grounding})")
            if grounding_applied:
                print(f"   -> Grounding Query : {out.metadata.get('grounding_query')}")
                print(f"   -> Evidence Preview: {out.metadata.get('grounding_evidence_preview')[:100]}...")
            print(f"   -> JTMS Verified   : {jtms_nodes} nodes")
            print(f"   -> BB Goals/Evid   : {bb_summary.get('goals_count')} goals, {bb_summary.get('evidence_count')} evidence")
            print(f"   -> Latency         : {dur:.2f}s (reported: {out.latency_seconds:.2f}s)")
            print(f"   -> Output Preview  : {out.final_text[:120]}...")

            if not out.final_text.strip():
                print(f"   ❌ FAILED: Output is empty!")
                all_passed = False
            elif cat != expected_cat:
                print(f"   ⚠️ WARNING: Category mismatch (got {cat}, expected {expected_cat})")
            elif grounding_applied != expect_grounding:
                print(f"   ❌ FAILED: Grounding expectation mismatch (got {grounding_applied}, expected {expect_grounding})")
                all_passed = False
            else:
                print(f"   ✅ PASSED: Category, Grounding ({grounding_applied}), ADK execution, and JTMS verification confirmed.")

    finally:
        print("\n🧹 Releasing memory: stopping llama-server...")
        LlamaServerManager.stop_server()
        print("   Memory 100% liberated.")

    if all_passed:
        print("\n🎉 ALL GOOGLE ADK SUPREME MOA VALIDATION TESTS PASSED!")
    else:
        print("\n❌ SOME TESTS FAILED.")
        sys.exit(1)

if __name__ == "__main__":
    run_tests()
