"""
Official A2A (Agent-to-Agent) Protocol Server & CLI for Google ADK Supreme MoA (v1).
------------------------------------------------------------------------------------
Exposes `GoogleAdkSupremeCategoryHybridMoA` over the standard A2A Protocol:
- Discovery: GET /.well-known/agent.json & GET /.well-known/agent-card.json
- Health:    GET /health
- JSON-RPC:  POST / (methods: `message/send`, `tasks/send`, `message/stream`,
             `tasks/sendSubscribe`, `tasks/get`, `tasks/cancel`)
Enriches A2A responses with telemetry DataParts and Artifacts (routed category,
Epistemic Blackboard summary, DisjunctiveJTMS belief DAG, Google Search grounding).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from .engine import GoogleAdkSupremeCategoryHybridMoA
from .llama_server import DEFAULT_HOST, DEFAULT_PORT, LlamaServerManager

# Singleton engine & task store for the A2A server process
_MOA_ENGINE: Optional[GoogleAdkSupremeCategoryHybridMoA] = None
_TASK_STORE: Dict[str, Dict[str, Any]] = {}


def get_moa_engine() -> GoogleAdkSupremeCategoryHybridMoA:
    global _MOA_ENGINE
    if _MOA_ENGINE is None:
        _MOA_ENGINE = GoogleAdkSupremeCategoryHybridMoA()
    return _MOA_ENGINE


def build_agent_card(host: str = "127.0.0.1", port: int = 8000, protocol: str = "http") -> Dict[str, Any]:
    """Constructs the standard A2A AgentCard descriptor."""
    base_url = f"{protocol}://{host}:{port}"
    return {
        "name": "google-adk-supreme-moa-v1",
        "description": (
            "Google ADK Supreme Category Champion Hybrid MoA (Generation 8.0). "
            "100% Local Apple Silicon Metal MPS execution, Zero Cloud, Zero Regex, "
            "with 6 specialized LlmAgents, DisjunctiveJTMS Epistemic Blackboard, "
            "and autonomous Google Search Grounding."
        ),
        "url": base_url,
        "version": "1.2.0",
        "protocolVersion": "0.2.5",
        "provider": {
            "organization": "Local-LLM R&D (Google ADK Autonomous Deliverable v1)",
            "url": base_url,
        },
        "integrated_top3_architectures": [
            {
                "rank": 1,
                "id": "topo_cosci_02_edb_empirical_probe",
                "name": "Cosci 02 (EDB Empirical Probe)",
                "score_global": 95.00,
            },
            {
                "rank": 2,
                "id": "topo_cosci_10_omni_epistemic_master",
                "name": "Cosci 10 (Omni-Epistemic Master)",
                "score_global": 94.17,
            },
            {
                "rank": 3,
                "id": "topo_cosci_11_adaptive_category_hybrid",
                "name": "Cosci 11 (Adaptive Category Hybrid)",
                "score_global": 92.17,
            },
        ],
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "defaultInputModes": ["text", "text/plain", "application/json"],
        "defaultOutputModes": ["text", "text/plain", "application/json"],
        "skills": [
            {
                "id": "adk-workspace-file-manager",
                "name": "ADK Sandboxed Workspace File Manager (Read / Write / List)",
                "description": "Secure file input/output management bounded strictly within the local workspace directory (`work/`). Allows agents to read context files, write structured long documents, and list workspace artifacts.",
                "tags": ["adk-tools", "workspace", "file-io", "sandbox"],
            },
            {
                "id": "adk-sandbox-code-calculator",
                "name": "ADK Sandbox Code-as-Calculation Generator & Executor (AST-Guarded)",
                "description": "Autonomous Google ADK LlmAgent (`adk_sandbox_code_generator`) that generates Python calculation scripts, validates AST safety, and executes them in an isolated subprocess with NIST/CODATA/NASA constants and self-healing repair.",
                "tags": ["adk-sandbox", "calculator", "python-ast", "code-generation"],
            },
            {
                "id": "topo-cosci-02-edb-empirical-probe",
                "name": "#1 Score Matrix (95.00/100) — Cosci 02 (EDB Empirical Probe)",
                "description": "Empirical Discovery Blackboard with Code-as-Reasoning Probe Generator, AST-Guarded SafeProbeHarness sandbox execution, and Reflexion planning.",
                "tags": ["top3", "cosci_02", "ast-sandbox", "empirical-probe"],
            },
            {
                "id": "topo-cosci-10-omni-epistemic-master",
                "name": "#2 Score Matrix (94.17/100) — Cosci 10 (Omni-Epistemic Master)",
                "description": "Multi-Worker Swarm (deepseek-r1:1.5b + smollm2:1.7b + qwen2.5:0.5b) with Disjunctive JTMS DAG and Sovereign Master Synthesis.",
                "tags": ["top3", "cosci_10", "swarm", "jtms"],
            },
            {
                "id": "topo-cosci-11-adaptive-category-hybrid",
                "name": "#3 Score Matrix (92.17/100) — Cosci 11 (Adaptive Category Hybrid)",
                "description": "Two-Tier Adaptive Category Router dynamically dispatching to Cosci 02 (Code AST, Policy, System) and Cosci 10 (Logic, Synthesis, Factual).",
                "tags": ["top3", "cosci_11", "adaptive-hybrid"],
            },
            {
                "id": "moa-intent-router",
                "name": "Zero-Regex Polyglot Semantic Router",
                "description": "Classifies queries across 6 specialized epistemic and technical categories (<0.02ms lexical + zero-shot SLM fallback).",
                "tags": ["routing", "moa", "zero-regex", "multilingual"],
                "examples": [
                    "Quelle est la capitale et la population de l'Australie ?",
                    "Write a Python function to compute the greatest common divisor (GCD) of two integers.",
                ],
            },
            {
                "id": "fast-factual-grounding",
                "name": "Fast-Path Factual & Google Search Grounding",
                "description": "Concise, language-faithful factual answering backed by Wikipedia and live Web search anchoring.",
                "tags": ["factual", "grounding", "search"],
            },
            {
                "id": "code-ast-invariant",
                "name": "Code & AST Invariant Engineering",
                "description": "Generates typed, idiomatic Python algorithms with docstrings and verification assertions.",
                "tags": ["code", "python", "algorithms"],
            },
            {
                "id": "non-monotonic-logic-jtms",
                "name": "Non-Monotonic AGM Logic & Disjunctive JTMS",
                "description": "Formal belief revision in First-Order Predicate Logic with truth-maintenance DAG verification.",
                "tags": ["logic", "jtms", "epistemic", "agm"],
            },
            {
                "id": "system-architecture",
                "name": "Principal Distributed Systems Architecture",
                "description": "5-phase fault-tolerant distributed systems design (CDC, dual-write, canary cutover, rollback fencing).",
                "tags": ["architecture", "distributed-systems", "sre"],
            },
            {
                "id": "policy-reconciliation",
                "name": "Normative Policy Reconciliation",
                "description": "Synthesizes conflicting enterprise or compliance rules into an unambiguous enforceable policy mandate.",
                "tags": ["policy", "compliance", "governance"],
            },
            {
                "id": "deep-complex-synthesis",
                "name": "Deep Comparative & Philosophical Synthesis",
                "description": "Structured 3-part dialectical and theoretical synthesis.",
                "tags": ["synthesis", "philosophy", "analysis"],
            },
        ],
    }


def extract_prompt_from_a2a_params(params: Dict[str, Any]) -> str:
    """Extracts the user text prompt from any standard A2A JSON-RPC message payload."""
    if not isinstance(params, dict):
        return ""

    # Direct prompt field fallback
    if isinstance(params.get("prompt"), str) and params["prompt"].strip():
        return params["prompt"].strip()

    message = params.get("message") or {}
    if isinstance(message, str):
        return message.strip()

    parts = message.get("parts") or params.get("parts") or []
    extracted_texts: List[str] = []
    for part in parts:
        if isinstance(part, str):
            extracted_texts.append(part)
        elif isinstance(part, dict):
            if "text" in part and isinstance(part["text"], str):
                extracted_texts.append(part["text"])
            elif part.get("kind") == "data" and isinstance(part.get("data"), dict):
                if "prompt" in part["data"]:
                    extracted_texts.append(str(part["data"]["prompt"]))

    return "\n".join(t.strip() for t in extracted_texts if t.strip())


def format_a2a_task_object(
    task_id: str,
    context_id: str,
    prompt: str,
    output_text: str,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Formats the execution output as a standard A2A Task + Message + Artifacts structure."""
    now_iso = datetime.now(timezone.utc).isoformat()
    agent_message_id = f"msg_agent_{uuid.uuid4().hex[:10]}"
    user_message_id = f"msg_user_{uuid.uuid4().hex[:10]}"

    agent_message = {
        "kind": "message",
        "messageId": agent_message_id,
        "role": "agent",
        "taskId": task_id,
        "contextId": context_id,
        "parts": [
            {
                "kind": "text",
                "type": "text",
                "text": output_text,
            },
            {
                "kind": "data",
                "type": "data",
                "data": metadata,
            },
        ],
        "metadata": {
            "routed_category": metadata.get("routed_category"),
            "adk_agent": metadata.get("adk_agent"),
            "latency_seconds": metadata.get("latency_seconds"),
            "grounding_applied": metadata.get("grounding_applied"),
        },
    }

    user_message = {
        "kind": "message",
        "messageId": user_message_id,
        "role": "user",
        "taskId": task_id,
        "contextId": context_id,
        "parts": [{"kind": "text", "type": "text", "text": prompt}],
    }

    artifacts = [
        {
            "artifactId": f"art_text_{task_id}",
            "name": "moa_synthesized_response",
            "description": f"Certified response from {metadata.get('adk_agent', 'MoA Agent')}",
            "parts": [
                {
                    "kind": "text",
                    "type": "text",
                    "text": output_text,
                }
            ],
        },
        {
            "artifactId": f"art_telemetry_{task_id}",
            "name": "epistemic_moa_telemetry",
            "description": "Epistemic Blackboard, DisjunctiveJTMS DAG, and Semantic Router Telemetry",
            "parts": [
                {
                    "kind": "data",
                    "type": "data",
                    "data": metadata,
                }
            ],
        },
    ]

    return {
        "kind": "task",
        "id": task_id,
        "contextId": context_id,
        "status": {
            "state": "completed",
            "timestamp": now_iso,
            "message": agent_message,
        },
        "artifacts": artifacts,
        "history": [user_message, agent_message],
        "metadata": metadata,
    }


async def handle_agent_card(request: Request) -> JSONResponse:
    host = request.url.hostname or "127.0.0.1"
    port = request.url.port or int(os.environ.get("A2A_PORT", "8000"))
    scheme = request.url.scheme or "http"
    return JSONResponse(build_agent_card(host=host, port=port, protocol=scheme))


async def handle_health(request: Request) -> JSONResponse:
    llama_healthy = LlamaServerManager.check_health(DEFAULT_HOST, DEFAULT_PORT)
    return JSONResponse({
        "status": "ok",
        "service": "google-adk-supreme-moa-v1",
        "protocol": "A2A/JSON-RPC-2.0",
        "architecture_tag": "topo_google_adk_supreme_moa",
        "llama_server_healthy": llama_healthy,
        "llama_server_endpoint": f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
        "active_tasks_cached": len(_TASK_STORE),
    })


async def handle_jsonrpc(request: Request) -> Any:
    """Main A2A JSON-RPC 2.0 Dispatcher."""
    try:
        body = await request.json()
    except Exception as e:
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {e}"},
            },
            status_code=400,
        )

    rpc_id = body.get("id", str(uuid.uuid4()))
    method = body.get("method", "")
    params = body.get("params") or {}

    # 1. Agent Card inquiry via JSON-RPC
    if method in ("agent/card", "agent/authenticatedExtendedCard"):
        host = request.url.hostname or "127.0.0.1"
        port = request.url.port or int(os.environ.get("A2A_PORT", "8000"))
        return JSONResponse({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": build_agent_card(host=host, port=port),
        })

    # 2. Task retrieval: tasks/get
    if method == "tasks/get":
        task_id = params.get("id") or params.get("taskId")
        if task_id and task_id in _TASK_STORE:
            return JSONResponse({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": _TASK_STORE[task_id],
            })
        return JSONResponse({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32001, "message": f"Task not found: {task_id}"},
        })

    # 3. Task cancellation: tasks/cancel
    if method == "tasks/cancel":
        task_id = params.get("id") or params.get("taskId")
        if task_id and task_id in _TASK_STORE:
            _TASK_STORE[task_id]["status"]["state"] = "canceled"
            return JSONResponse({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": _TASK_STORE[task_id],
            })
        return JSONResponse({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32001, "message": f"Task not found: {task_id}"},
        })

    # 4. Synchronous / Standard A2A Send: message/send or tasks/send
    if method in ("message/send", "tasks/send"):
        prompt = extract_prompt_from_a2a_params(params)
        if not prompt:
            return JSONResponse({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": -32602, "message": "Invalid params: No text prompt found in message.parts"},
            })

        task_id = (
            params.get("id")
            or (params.get("message") or {}).get("taskId")
            or f"task_{uuid.uuid4().hex[:10]}"
        )
        context_id = (
            params.get("contextId")
            or (params.get("message") or {}).get("contextId")
            or f"ctx_{uuid.uuid4().hex[:8]}"
        )

        try:
            engine = get_moa_engine()
            arch_id = (
                params.get("architecture")
                or (params.get("metadata") or {}).get("architecture")
                or ((params.get("message") or {}).get("metadata") or {}).get("architecture")
            )
            reflection_lvl = (
                params.get("reflection_level")
                or (params.get("metadata") or {}).get("reflection_level")
                or ((params.get("message") or {}).get("metadata") or {}).get("reflection_level")
            )
            out = await engine.execute_async(
                prompt=prompt,
                task_id=task_id,
                architecture_id=arch_id,
                reflection_level=reflection_lvl,
            )
            meta = dict(out.metadata)
            meta["latency_seconds"] = out.latency_seconds
            meta["architecture_tag"] = out.architecture_tag

            task_obj = format_a2a_task_object(
                task_id=task_id,
                context_id=context_id,
                prompt=prompt,
                output_text=out.final_text,
                metadata=meta,
            )
            _TASK_STORE[task_id] = task_obj
            return JSONResponse({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": task_obj,
            })
        except Exception as e:
            return JSONResponse({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": -32603, "message": f"MoA Execution Error: {e}"},
            })

    # 5. Streaming A2A Send: message/stream or tasks/sendSubscribe
    if method in ("message/stream", "tasks/sendSubscribe"):
        prompt = extract_prompt_from_a2a_params(params)
        if not prompt:
            return JSONResponse({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": -32602, "message": "Invalid params: No text prompt found in message.parts"},
            })

        task_id = (
            params.get("id")
            or (params.get("message") or {}).get("taskId")
            or f"task_{uuid.uuid4().hex[:10]}"
        )
        context_id = (
            params.get("contextId")
            or (params.get("message") or {}).get("contextId")
            or f"ctx_{uuid.uuid4().hex[:8]}"
        )
        arch_id = (
            params.get("architecture")
            or (params.get("metadata") or {}).get("architecture")
            or ((params.get("message") or {}).get("metadata") or {}).get("architecture")
        )
        reflection_lvl = (
            params.get("reflection_level")
            or (params.get("metadata") or {}).get("reflection_level")
            or ((params.get("message") or {}).get("metadata") or {}).get("reflection_level")
        )

        async def event_generator():
            engine = get_moa_engine()
            # Emit working status event
            working_evt = {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "kind": "status-update",
                    "taskId": task_id,
                    "contextId": context_id,
                    "status": {
                        "state": "working",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "message": {
                            "kind": "message",
                            "role": "agent",
                            "parts": [{"kind": "text", "text": "Routing intent & initializing Epistemic Blackboard..."}],
                        },
                    },
                    "final": False,
                },
            }
            yield f"data: {json.dumps(working_evt, ensure_ascii=False)}\n\n"

            out = await engine.execute_async(
                prompt=prompt,
                task_id=task_id,
                architecture_id=arch_id,
                reflection_level=reflection_lvl,
            )
            meta = dict(out.metadata)
            meta["latency_seconds"] = out.latency_seconds
            meta["architecture_tag"] = out.architecture_tag

            task_obj = format_a2a_task_object(
                task_id=task_id,
                context_id=context_id,
                prompt=prompt,
                output_text=out.final_text,
                metadata=meta,
            )
            _TASK_STORE[task_id] = task_obj

            final_evt = {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": task_obj,
            }
            yield f"data: {json.dumps(final_evt, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    return JSONResponse({
        "jsonrpc": "2.0",
        "id": rpc_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    })


def create_app() -> Starlette:
    routes = [
        Route("/.well-known/agent.json", handle_agent_card, methods=["GET"]),
        Route("/.well-known/agent-card.json", handle_agent_card, methods=["GET"]),
        Route("/health", handle_health, methods=["GET"]),
        Route("/", handle_jsonrpc, methods=["POST"]),
        Route("/a2a", handle_jsonrpc, methods=["POST"]),
    ]
    app = Starlette(routes=routes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


def ask_a2a_endpoint(
    url: str,
    prompt: str,
    architecture: Optional[str] = None,
    reflection_level: Optional[str] = None,
) -> Dict[str, Any]:
    """Sends a standard A2A `message/send` JSON-RPC 2.0 request to a running A2A server."""
    msg_meta: Dict[str, Any] = {}
    if architecture:
        msg_meta["architecture"] = architecture
    if reflection_level:
        msg_meta["reflection_level"] = reflection_level

    params: Dict[str, Any] = {
        "message": {
            "kind": "message",
            "messageId": f"msg_{uuid.uuid4().hex[:8]}",
            "role": "user",
            "parts": [{"kind": "text", "text": prompt}],
            "metadata": msg_meta,
        }
    }
    if architecture:
        params["architecture"] = architecture
    if reflection_level:
        params["reflection_level"] = reflection_level

    payload = {
        "jsonrpc": "2.0",
        "id": f"cli_{uuid.uuid4().hex[:8]}",
        "method": "message/send",
        "params": params,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser(
        description="Google ADK Supreme MoA v1 — Standalone A2A Server & CLI"
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the A2A HTTP JSON-RPC 2.0 server daemon.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("A2A_HOST", "127.0.0.1"),
        help="A2A Server bind host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("A2A_PORT", "8000")),
        help="A2A Server bind port (default: 8000)",
    )
    parser.add_argument(
        "--arch",
        "--config",
        dest="arch",
        default=os.environ.get("MOA_DEFAULT_ARCH", None),
        help=(
            "Select target MoA architecture or JSON config path: "
            "'topo_google_adk_supreme_moa' (default), "
            "'topo_cosci_02_edb_empirical_probe' (or 'cosci_02'), "
            "'topo_cosci_10_omni_epistemic_master' (or 'cosci_10'), "
            "'topo_cosci_11_adaptive_category_hybrid' (or 'cosci_11')."
        ),
    )
    parser.add_argument(
        "--reflection",
        dest="reflection",
        default=os.environ.get("MOA_REFLECTION_LEVEL", "NONE"),
        help=(
            "Select configurable multi-pass reflection level: "
            "'NONE' (1 pass, default), "
            "'LOW' (2 passes: Pass 1 + Pass 2 claim verification), "
            "'MEDIUM' (3 passes: Pass 1 + NLI Critic + Consolidated synthesis), "
            "'HIGH' (4 passes: Pass 1 + Parallel Adversarial & Formal Audit + Sandbox Probe + Sovereign Verdict)."
        ),
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Send a question over A2A (auto-uses running A2A server or executes in-process).",
    )
    parser.add_argument(
        "--card",
        action="store_true",
        help="Print the A2A AgentCard JSON descriptor and exit.",
    )
    parser.add_argument(
        "--stop",
        action="store_true",
        help="Stop managed llama-server background daemon and free GPU/RAM.",
    )
    args = parser.parse_args()

    # Normalize --arch if user passed a file path like config/topo_cosci_02_edb_empirical_probe.json
    selected_arch = args.arch
    if selected_arch:
        base = os.path.basename(selected_arch)
        if base.endswith(".json"):
            selected_arch = base[:-5]
        os.environ["MOA_DEFAULT_ARCH"] = selected_arch

    selected_reflection = (args.reflection or "NONE").strip().upper()
    if selected_reflection not in ("NONE", "LOW", "MEDIUM", "HIGH"):
        selected_reflection = "NONE"
    os.environ["MOA_REFLECTION_LEVEL"] = selected_reflection

    if args.stop:
        LlamaServerManager.stop_server()
        print("✅ Managed llama-server stopped and GPU/RAM freed.")
        return

    if args.card:
        print(json.dumps(build_agent_card(host=args.host, port=args.port), indent=2, ensure_ascii=False))
        return

    if args.ask:
        target_url = f"http://{args.host}:{args.port}/"
        # Check if A2A server is already listening on target_url
        server_alive = False
        try:
            with urllib.request.urlopen(f"http://{args.host}:{args.port}/health", timeout=1.5) as r:
                server_alive = r.status == 200
        except Exception:
            server_alive = False

        if server_alive:
            resp = ask_a2a_endpoint(
                target_url,
                args.ask,
                architecture=selected_arch,
                reflection_level=selected_reflection,
            )
            if "error" in resp:
                print(f"❌ A2A RPC Error: {resp['error']}")
                return
            result = resp.get("result", {})
            status_msg = (result.get("status") or {}).get("message") or {}
            parts = status_msg.get("parts") or []
            text_out = ""
            meta_out = result.get("metadata") or {}
            for p in parts:
                if p.get("kind") == "text":
                    text_out = p.get("text", "")
                elif p.get("kind") == "data":
                    meta_out = p.get("data", meta_out)
            print(f"\n=== 🤖 A2A RESPONSE (via Live A2A Server | Arch: {meta_out.get('architecture_tag', selected_arch or 'default')} | Reflection: {meta_out.get('reflection_level', selected_reflection)}) ===")
            print(text_out)
            print("\n=== 📊 A2A TELEMETRY ===")
            print(json.dumps({
                "architecture_tag": meta_out.get("architecture_tag"),
                "reflection_level": meta_out.get("reflection_level"),
                "passes_executed": meta_out.get("passes_executed"),
                "routed_category": meta_out.get("routed_category"),
                "adk_agent": meta_out.get("adk_agent"),
                "latency_seconds": meta_out.get("latency_seconds"),
                "grounding_applied": meta_out.get("grounding_applied"),
                "jtms_verified_nodes": meta_out.get("jtms_verified_nodes"),
            }, indent=2, ensure_ascii=False))
        else:
            # Execute directly via engine and format as A2A JSON-RPC response
            engine = get_moa_engine()
            out = engine.execute(
                prompt=args.ask,
                architecture_id=selected_arch,
                reflection_level=selected_reflection,
            )
            meta = dict(out.metadata)
            meta["latency_seconds"] = out.latency_seconds
            print(f"\n=== 🤖 A2A RESPONSE (Direct Standalone Engine | Arch: {out.architecture_tag} | Reflection: {meta.get('reflection_level', selected_reflection)}) ===")
            print(out.final_text)
            print("\n=== 📊 A2A TELEMETRY ===")
            print(json.dumps({
                "architecture_tag": out.architecture_tag,
                "reflection_level": meta.get("reflection_level"),
                "passes_executed": meta.get("passes_executed"),
                "routed_category": meta.get("routed_category"),
                "adk_agent": meta.get("adk_agent"),
                "latency_seconds": meta.get("latency_seconds"),
                "grounding_applied": meta.get("grounding_applied"),
                "jtms_verified_nodes": meta.get("jtms_verified_nodes"),
            }, indent=2, ensure_ascii=False))
        return

    # Default or --serve: Start Uvicorn A2A server
    import uvicorn

    LlamaServerManager.ensure_server_running()
    app = create_app()
    print(f"🚀 [MoA v1 A2A Server] Listening on http://{args.host}:{args.port} (Default Arch: {selected_arch or 'topo_google_adk_supreme_moa'} | Reflection: {selected_reflection})")
    print(f"🔎 [AgentCard Discovery] http://{args.host}:{args.port}/.well-known/agent.json")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
