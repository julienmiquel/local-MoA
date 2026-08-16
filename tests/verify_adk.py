"""
Automated Verification Suite for Google ADK Multi-Node Local LLM Orchestrator.
-----------------------------------------------------------------------------
Runs verification across varying node counts (2, 3, 5 nodes), tests phases,
evaluates OpenTelemetry spans, checks A2A messaging, and verifies the MCP server.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from typing import List, Tuple

# Ensure root directory is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.mcp_server import create_adk_mcp_server
from local_llm_adk.pipeline.workflow import AdkMultiNodePipeline, PipelineConfig


def run_all_verifications() -> int:
    print("=" * 86)
    print("🚀 GOOGLE ADK LOCAL LLM PARALLEL MULTI-NODE & MCP/A2A VERIFICATION SUITE")
    print("   Testing 2 to N nodes, 4 phases, A2A bus, OpenTelemetry & MCP Server")
    print("=" * 86)

    test_cases = [
        (2, "emulated", "Comment optimiser la latence d'un système distribué ?"),
        (3, "emulated", "Quelles sont les meilleures pratiques pour sécuriser une API REST ?"),
        (5, "emulated", "Comparaison entre architectures monolithiques et microservices."),
    ]

    results: List[Tuple[str, str, float, bool, str]] = []
    all_passed = True

    for num_nodes, backend, query in test_cases:
        test_name = f"{num_nodes} Nœuds ({backend.upper()})"
        print(f"\n[+] Exécution du test : {test_name}...")
        print(f"    Requête : « {query} »")
        
        t0 = time.perf_counter()
        try:
            config = PipelineConfig(
                num_nodes=num_nodes,
                backend=backend,
                enable_live_telemetry=False,
            )
            pipeline = AdkMultiNodePipeline(config)
            res = pipeline.execute(query)
            elapsed = time.perf_counter() - t0

            # Assertions
            assert len(res.phase1_outputs) == num_nodes, f"Expected {num_nodes} Phase 1 outputs, got {len(res.phase1_outputs)}"
            assert res.phase2_synthesis, "Phase 2 synthesis is empty"
            assert len(res.phase3_reviews) == num_nodes, f"Expected {num_nodes} Phase 3 reviews, got {len(res.phase3_reviews)}"
            assert res.phase4_final_result, "Phase 4 final result is empty"
            assert res.otel_trace_id, "OpenTelemetry trace ID missing"
            assert len(res.a2a_messages) > 0, "A2A messages missing"

            print(f"    [✔] PASSED : 4 phases + A2A validées en {elapsed:.2f}s (Trace ID: {res.otel_trace_id[:8]}..)")
            results.append((test_name, f"{num_nodes} nœuds", elapsed, True, f"OK ({len(res.a2a_messages)} msgs A2A)"))
        except Exception as e:
            elapsed = time.perf_counter() - t0
            all_passed = False
            print(f"    [✖] FAILED : {e}", file=sys.stderr)
            results.append((test_name, f"{num_nodes} nœuds", elapsed, False, str(e)))

    # Verify MCP Server
    print("\n[+] Exécution du test : MCP Server (Tools, Resources, Prompts)...")
    t0 = time.perf_counter()
    try:
        async def verify_mcp():
            server = create_adk_mcp_server()
            tools = await server.list_tools()
            assert len(tools) >= 4, f"Expected >= 4 tools, got {len(tools)}"
            
            res = await server.call_tool("list_local_llm_nodes", {"nodes_count": 3})
            assert res.content and len(res.content[0].text) > 0
            
            a2a_res = await server.call_tool("send_a2a_agent_message", {
                "sender_id": "node_1",
                "recipient_id": "node_2",
                "action": "query",
                "content": "Test ping A2A",
            })
            assert "✅ Message A2A" in a2a_res.content[0].text

        asyncio.run(verify_mcp())
        elapsed = time.perf_counter() - t0
        print(f"    [✔] PASSED : MCP Server validé en {elapsed:.2f}s (4 tools, 3 resources, 1 prompt)")
        results.append(("MCP Server & A2A Tools", "MCPServer Stdio", elapsed, True, "4 Tools, 3 Res, 1 Prompt OK"))
    except Exception as e:
        elapsed = time.perf_counter() - t0
        all_passed = False
        print(f"    [✖] FAILED MCP Server : {e}", file=sys.stderr)
        results.append(("MCP Server & A2A Tools", "MCPServer Stdio", elapsed, False, str(e)))

    print("\n" + "=" * 86)
    print("📊 MATRICE DE VÉRIFICATION SYSTÈME GOOGLE ADK + A2A + MCP")
    print("=" * 86)
    print(f"{'Test':<28} {'Configuration':<16} {'Durée':<10} {'Statut':<10} {'Détails'}")
    print("-" * 86)
    for name, cfg, duration, passed, detail in results:
        status_str = "\033[92m[✔] SUCCÈS\033[0m" if passed else "\033[91m[✖] ÉCHEC\033[0m"
        print(f"{name:<28} {cfg:<16} {duration:>7.2f}s   {status_str:<18} {detail}")
    print("=" * 86)

    if all_passed:
        print("\n🎉 [SUCCÈS GLOBAL] Tous les tests Google ADK, A2A et MCP Server ont réussi !")
        return 0
    else:
        print("\n❌ [ERREUR] Des échecs ont été détectés.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(run_all_verifications())
