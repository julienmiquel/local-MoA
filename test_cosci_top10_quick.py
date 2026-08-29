#!/usr/bin/env python3
"""
Quick Verification Suite for all 10 Co-Scientist Variation Architectures.
-------------------------------------------------------------------------
Executes 1 prompt across all 10 architectures to verify end-to-end execution,
tracing, AST sandboxing, JTMS cascades, and synthesis.
"""

import json
import os
import sys
import time
from datetime import datetime

# Auto re-exec in .venv
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.architectures.registry import get_architecture

COSCI_ARCHS = [
    ("topo_cosci_01_dgbs_swarm", "DGBS Swarm Orchestrator"),
    ("topo_cosci_02_edb_empirical_probe", "EDB Empirical Sandbox Grounder"),
    ("topo_cosci_03_seb_speculative_rollback", "SEB Speculative Rollback Engine"),
    ("topo_cosci_04_rsb_goal_tree_swarm", "RSB Hierarchical Goal Tree Swarm"),
    ("topo_cosci_05_eab_vector_anchor", "EAB Vector Anchor & Gap Filler"),
    ("topo_cosci_06_jtms_empirical_prober", "Neuro-Symbolic JTMS Empirical Prober"),
    ("topo_cosci_07_speculative_swarm_stack", "Speculative Swarm Stack"),
    ("topo_cosci_08_empirical_vector_anchor", "Empirical Vector Anchor Blackboard"),
    ("topo_cosci_09_jtms_vector_anchor", "JTMS Vector Anchor Network"),
    ("topo_cosci_10_omni_epistemic_master", "Omni-Epistemic Master Engine"),
]

TEST_PROMPT = "Suppose all birds can fly, and penguins are birds. But newly verified biology confirms penguins cannot fly. Deduce and formalize the updated belief state without logical contradiction."

def main():
    print("=" * 80)
    print("🧪 Quick Verification: Top-10 Co-Scientist Variations")
    print("=" * 80)

    summary_results = []
    for tag, name in COSCI_ARCHS:
        print(f"\n▶ Testing [{tag}] ({name})...", end="", flush=True)
        t0 = time.perf_counter()
        try:
            arch = get_architecture(tag)
            out = arch.execute(TEST_PROMPT)
            lat = round(time.perf_counter() - t0, 2)
            preview = (out.final_text or out.synthesized_text or "")[:120].replace("\n", " ")
            stages = len(out.intermediate_traces)
            print(f" [PASS] ({lat}s, {stages} stages)")
            print(f"   Output: {preview}...")
            summary_results.append({
                "tag": tag,
                "name": name,
                "latency_s": lat,
                "status": "PASS",
                "stages": stages,
                "output_len": len(out.final_text or out.synthesized_text or ""),
            })
        except Exception as e:
            print(f" [FAIL] Error: {e}")
            summary_results.append({
                "tag": tag,
                "name": name,
                "status": "FAIL",
                "error": str(e),
            })

    print("\n" + "=" * 80)
    print("📊 Summary Results:")
    print("=" * 80)
    for r in summary_results:
        st = r["status"]
        if st == "PASS":
            print(f"  ✅ {r['tag']:<40} | {r['name']:<42} | {r['latency_s']:>5.2f}s | {r['stages']} stages")
        else:
            print(f"  ❌ {r['tag']:<40} | {r['name']:<42} | {r.get('error')}")

    out_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "quick_verification_cosci_10_results.json")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)
    print(f"\n✓ Saved quick verification summary to: {out_file}")

if __name__ == "__main__":
    main()
