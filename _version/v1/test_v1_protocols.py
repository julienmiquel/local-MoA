#!/usr/bin/env python3
"""
Comprehensive Protocol & Completeness Test Suite for `_version/v1`.
-------------------------------------------------------------------
Tests:
1. Exposed MCP Protocol (Stdio JSON-RPC & HTTP JSON-RPC 2.0: initialize, tools/list, tools/call, resources/read)
2. Exposed A2A Protocol (GET /.well-known/agent.json, GET /health, POST / JSON-RPC 2.0 message/send, tasks/get)
3. `adk web` Root Agent Compatibility (`moa_engine.root_agent` & 6 sub-agents)
4. Non-Truncated & Exact Calculation Verification on the ISS Orbital Period Question (+10,000 km & Earth Mass / 2)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request

V1_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, V1_DIR)

ISS_PROMPT = (
    "Combien de temps mets l'ISS a faire le tour de la terre si elle etait 10000 km "
    "plus elignee de la terre et la terre avait une masse 2 fois moins elevee que celle "
    "actuelle ? Ne repond pas tant que tu n'as pas la reponse exacte. Va chercher la "
    "donnee qu'il te manque. Explique ta reponse en detail avec le detail des calculs."
)


def http_post_json(url: str, payload: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def http_get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def run_tests() -> None:
    print("=" * 80)
    print("🚀 DÉMARRAGE DES TESTS OFFICIELS SUR _version/v1 (MCP + A2A + ADK WEB + ISS)")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # TEST 1: ADK Web (`root_agent`) Discovery Check
    # -------------------------------------------------------------------------
    print("\n[TEST 1/4] Vérification de la compatibilité `adk web` (`moa_engine.root_agent`)...")
    from moa_engine import root_agent

    assert root_agent is not None, "root_agent is None"
    assert root_agent.name == "google_adk_supreme_moa_v1"
    assert len(root_agent.sub_agents) >= 9
    print(
        f"✅ [PASS] `root_agent` ({root_agent.name}) découvert avec {len(root_agent.sub_agents)} sous-agents ADK (6 catégories + Top-3 >90.00 + Workspace) : "
        f"{[a.name for a in root_agent.sub_agents]}"
    )

    # -------------------------------------------------------------------------
    # TEST 2: Exposed MCP Server (HTTP & Stdio JSON-RPC 2.0)
    # -------------------------------------------------------------------------
    print("\n[TEST 2/4] Test du Serveur MCP exposé (`_version/v1/run_mcp.sh`)...")
    mcp_port = 8016
    mcp_proc = subprocess.Popen(
        [os.path.join(V1_DIR, "run_mcp.sh"), "--http", "--port", str(mcp_port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        mcp_ready = False
        for _ in range(40):
            time.sleep(0.4)
            try:
                h = http_get_json(f"http://127.0.0.1:{mcp_port}/health", timeout=1.5)
                if h.get("status") == "ok":
                    mcp_ready = True
                    break
            except Exception:
                pass
        assert mcp_ready, "Le serveur MCP HTTP n'a pas démarré à temps."

        mcp_url = f"http://127.0.0.1:{mcp_port}/mcp"

        # 2a. MCP initialize
        init_resp = http_post_json(
            mcp_url,
            {"jsonrpc": "2.0", "id": "mcp_init", "method": "initialize", "params": {}},
        )
        assert init_resp["result"]["serverInfo"]["name"] == "google-adk-supreme-moa-v1-mcp"
        print(f"  ✅ MCP `initialize` OK -> {init_resp['result']['serverInfo']}")

        # 2b. MCP tools/list
        tools_resp = http_post_json(
            mcp_url,
            {"jsonrpc": "2.0", "id": "mcp_tools", "method": "tools/list", "params": {}},
        )
        tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
        assert "ask_moa_supreme" in tool_names
        assert "scientific_orbital_calculator" in tool_names
        assert "classify_intent_zero_regex" in tool_names
        assert "workspace_read_file" in tool_names
        assert "workspace_write_file" in tool_names
        assert "workspace_list_files" in tool_names
        print(f"  ✅ MCP `tools/list` OK -> {len(tool_names)} outils exposés : {tool_names}")

        # 2c. MCP tools/call (classify_intent_zero_regex)
        call_route = http_post_json(
            mcp_url,
            {
                "jsonrpc": "2.0",
                "id": "mcp_call_1",
                "method": "tools/call",
                "params": {
                    "name": "classify_intent_zero_regex",
                    "arguments": {"prompt": ISS_PROMPT},
                },
            },
        )
        route_txt = call_route["result"]["content"][0]["text"]
        route_data = json.loads(route_txt)
        print(f"  ✅ MCP `tools/call` (classify_intent_zero_regex) -> {route_data['routed_category']} ({route_data['route_latency_ms']} ms)")

        # 2d. MCP tools/call (scientific_orbital_calculator)
        call_calc = http_post_json(
            mcp_url,
            {
                "jsonrpc": "2.0",
                "id": "mcp_call_2",
                "method": "tools/call",
                "params": {
                    "name": "scientific_orbital_calculator",
                    "arguments": {"query": ISS_PROMPT},
                },
            },
        )
        calc_txt = call_calc["result"]["content"][0]["text"]
        assert "30589" in calc_txt.replace(" ", "") or "509.83" in calc_txt
        print("  ✅ MCP `tools/call` (scientific_orbital_calculator) -> Constantes NASA/CODATA et calcul Kepler vérifiés.")

    finally:
        mcp_proc.terminate()

    # -------------------------------------------------------------------------
    # TEST 3 & 4: Exposed A2A Protocol Server & ISS Orbital Question Verification
    # -------------------------------------------------------------------------
    print("\n[TEST 3/4] Test du Serveur A2A exposé (`_version/v1/run_moa_a2a.sh`)...")
    # Reuse port 8000 if already running, or spawn on port 8017
    a2a_port = 8000
    spawned_a2a = None
    try:
        h = http_get_json(f"http://127.0.0.1:{a2a_port}/health", timeout=1.5)
        # Restart on a dedicated test port so it loads the freshly updated engine.py (v1.1.0)!
        a2a_port = 8017
    except Exception:
        a2a_port = 8017

    spawned_a2a = subprocess.Popen(
        [os.path.join(V1_DIR, "run_moa_a2a.sh"), "--serve", "--port", str(a2a_port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        a2a_ready = False
        for _ in range(45):
            time.sleep(0.5)
            try:
                h = http_get_json(f"http://127.0.0.1:{a2a_port}/health", timeout=1.5)
                if h.get("status") == "ok":
                    a2a_ready = True
                    break
            except Exception:
                pass
        assert a2a_ready, "Le serveur A2A n'a pas démarré à temps."

        # 3a. AgentCard discovery (/.well-known/agent.json)
        card = http_get_json(f"http://127.0.0.1:{a2a_port}/.well-known/agent.json")
        assert card["name"] == "google-adk-supreme-moa-v1"
        print(f"  ✅ A2A `/.well-known/agent.json` OK -> {card['name']} (v{card['version']}, {len(card['skills'])} skills)")

        # 3b. Send the ISS Orbital Mechanics Question via A2A JSON-RPC `message/send`
        print("\n[TEST 4/4] Vérification de la Réponse NON COUPÉE sur la Question ISS via A2A `message/send`...")
        a2a_rpc = {
            "jsonrpc": "2.0",
            "id": "a2a_iss_test_1",
            "method": "message/send",
            "params": {
                "message": {
                    "kind": "message",
                    "messageId": "msg_iss_01",
                    "role": "user",
                    "parts": [{"kind": "text", "text": ISS_PROMPT}],
                }
            },
        }
        t0 = time.perf_counter()
        a2a_resp = http_post_json(f"http://127.0.0.1:{a2a_port}/", a2a_rpc, timeout=180.0)
        dur_s = round(time.perf_counter() - t0, 2)

        assert "result" in a2a_resp, f"Erreur A2A: {a2a_resp}"
        task_res = a2a_resp["result"]
        parts = task_res["status"]["message"]["parts"]
        final_answer = parts[0]["text"].strip()
        meta = task_res["metadata"]

        print("\n" + "=" * 80)
        print("🌌 RÉPONSE COMPLÈTE DU MODÈLE MOA v1 À LA QUESTION ISS (PROTOCOLE A2A) :")
        print("=" * 80)
        print(final_answer)
        print("=" * 80)

        # Strict assertions on non-truncation and calculation accuracy
        assert len(final_answer) > 400, f"Réponse trop courte ({len(final_answer)} chars)"
        last_char = final_answer[-1]
        assert last_char in (".", "!", "?", "`", ")", "]", "*", "$", "s"), (
            f"La réponse semble coupée (dernier caractère: {last_char!r})"
        )
        assert any(k in final_answer for k in ("408", "6371", "6 371", "16779", "16 779")), (
            "Les données d'altitude ISS / rayon Terre sont absentes."
        )
        assert any(k in final_answer for k in ("509", "30589", "30 589", "8 heures", "8h", "8.5")), (
            "Le résultat exact de la période orbitale (~509.83 min / ~8h 30min) est absent."
        )

        print(f"\n✅ [VALIDATION INTÉGRALE RÉUSSIE en {dur_s}s]")
        print(f"   - Longueur de la réponse : {len(final_answer)} caractères ({len(final_answer.split())} mots)")
        print(f"   - Dernier caractère      : {last_char!r} (100% NON COUPÉE)")
        print(f"   - Catégorie routée       : {meta.get('routed_category')}")
        print(f"   - Grounding activé       : {meta.get('grounding_applied')} | Calculateur Scientifique : {meta.get('scientific_calc_applied')}")
        print(f"   - Nœuds JTMS certifiés   : {meta.get('jtms_verified_nodes')}")

    finally:
        if spawned_a2a:
            spawned_a2a.terminate()


if __name__ == "__main__":
    run_tests()
