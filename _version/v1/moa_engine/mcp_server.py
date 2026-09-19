"""
Official MCP (Model Context Protocol) Server for Google ADK Supreme MoA (v1).
-----------------------------------------------------------------------------
Supports Dual-Transport MCP Execution:
1) Standard Stdio JSON-RPC (`--stdio`) via `mcp.server.mcpserver.MCPServer`
2) Streamable HTTP JSON-RPC 2.0 & SSE (`--http --port 8005`) via Starlette/Uvicorn
   implementing `initialize`, `tools/list`, `tools/call`, `resources/list`,
   `resources/read`, `prompts/list`, and `prompts/get`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .engine import (
    GoogleAdkSupremeCategoryHybridMoA,
    google_search,
    scientific_orbital_calculator,
)
from .llama_server import DEFAULT_HOST, DEFAULT_PORT, LlamaServerManager
from .top3_architectures import adk_sandbox_code_calculator
from .workspace_tool import (
    list_workspace_files,
    read_workspace_file,
    write_workspace_file,
)

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="[%(asctime)s] [MCP-v1] %(message)s",
)
logger = logging.getLogger("moa_v1.mcp")

_MCP_ENGINE: Optional[GoogleAdkSupremeCategoryHybridMoA] = None
_LAST_OUTPUT_DICT: Optional[Dict[str, Any]] = None


def get_engine() -> GoogleAdkSupremeCategoryHybridMoA:
    global _MCP_ENGINE
    if _MCP_ENGINE is None:
        _MCP_ENGINE = GoogleAdkSupremeCategoryHybridMoA()
    return _MCP_ENGINE


# ==============================================================================
# MCP Tool & Resource Definitions (Shared across Stdio and HTTP JSON-RPC)
# ==============================================================================

MCP_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "ask_moa_supreme",
        "description": (
            "Exécute l'architecture championne Google ADK Supreme MoA (v1) avec routage sémantique "
            "zéro-regex, Grounding googleSearch, calculateur scientifique exact, DisjunctiveJTMS "
            "et niveau de réflexion multi-passes configurable (NONE, LOW, MEDIUM, HIGH)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "La question ou instruction à soumettre à l'architecture MoA.",
                },
                "reflection_level": {
                    "type": "string",
                    "description": "Niveau de réflexion configurable : 'NONE' (1 passe, défaut), 'LOW' (2 passes avec vérification des affirmations), 'MEDIUM' (3 passes), 'HIGH' (4 passes).",
                    "default": "NONE",
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "classify_intent_zero_regex",
        "description": (
            "Classifie une requête utilisateur parmi les 6 catégories spécialisées MoA "
            "(FAST_FACTUAL, CODE_AST_INVARIANT, NON_MONOTONIC_LOGIC, SYSTEM_ARCHITECTURE, "
            "POLICY_RECONCILIATION, DEEP_COMPLEX_SYNTHESIS) sans aucune expression régulière."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Le texte de la requête à classifier.",
                }
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "scientific_orbital_calculator",
        "description": (
            "Recherche les constantes astrophysiques certifiées (NASA/CODATA : altitude ISS, masse et "
            "rayon de la Terre, constante G) et calcule avec une précision exacte les périodes orbitales "
            "(3e loi de Kepler)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "L'énoncé du problème physique ou orbital à résoudre.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "google_search_grounding",
        "description": (
            "Interroge Wikipedia et le Web en direct pour ancrer factuellement une réponse."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Requête de recherche factuelle.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Nombre maximal de sources à extraire (défaut: 3).",
                    "default": 3,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_epistemic_jtms_status",
        "description": (
            "Retourne l'état du tableau noir épistémique (EpistemicBlackboard) et du graphe "
            "de vérité DisjunctiveJTMS de la dernière délibération."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "execute_top3_architecture",
        "description": (
            "Exécute directement l'une des 3 meilleures architectures (>90.00 sur la matrice des scores) "
            "intégrées dans _version/v1 : #1 topo_cosci_02_edb_empirical_probe (95.00/100), "
            "#2 topo_cosci_10_omni_epistemic_master (94.17/100), ou #3 topo_cosci_11_adaptive_category_hybrid (92.17/100)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "architecture_id": {
                    "type": "string",
                    "description": (
                        "Identifiant de l'architecture Top-3 à exécuter : "
                        "'topo_cosci_02_edb_empirical_probe' (#1 - 95.00), "
                        "'topo_cosci_10_omni_epistemic_master' (#2 - 94.17), ou "
                        "'topo_cosci_11_adaptive_category_hybrid' (#3 - 92.17)."
                    ),
                    "default": "topo_cosci_02_edb_empirical_probe",
                },
                "prompt": {
                    "type": "string",
                    "description": "La question ou tâche à soumettre à l'architecture choisie.",
                },
                "reflection_level": {
                    "type": "string",
                    "description": "Niveau de réflexion configurable : 'NONE', 'LOW', 'MEDIUM', 'HIGH'.",
                    "default": "NONE",
                },
            },
            "required": ["architecture_id", "prompt"],
        },
    },
    {
        "name": "adk_sandbox_code_calculator",
        "description": (
            "Générateur et exécuteur de code Python dans une sandbox Google ADK sécurisée (AST-Guarded) "
            "pour effectuer des calculs mathématiques, physiques, financiers ou algorithmiques exacts. "
            "Génère automatiquement le script Python via l'agent ADK `adk_sandbox_code_generator`, "
            "vérifie son arbre syntaxique AST, et l'exécute avec les constantes NIST/CODATA/NASA préchargées."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "problem": {
                    "type": "string",
                    "description": "L'énoncé du calcul ou problème mathématique/physique à résoudre par code Python.",
                },
                "custom_python_code": {
                    "type": "string",
                    "description": "Optionnel : code Python personnalisé à exécuter directement dans la sandbox ADK AST-Guarded.",
                    "default": "",
                },
            },
            "required": ["problem"],
        },
    },
    {
        "name": "get_score_matrix_top_architectures",
        "description": (
            "Retourne la matrice officielle des scores des architectures dépassant 90.00/100 "
            "(Cosci 02: 95.00, Cosci 10: 94.17, Cosci 11: 92.17, Cosci 12: 90.83) et leur statut d'intégration dans v1."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "workspace_read_file",
        "description": "Lit le contenu textuel d'un fichier dans le répertoire de travail sécurisé (`work/`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Chemin relatif du fichier à lire dans le répertoire de travail.",
                },
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "workspace_write_file",
        "description": "Écrit ou ajoute du texte dans un fichier du répertoire de travail sécurisé (`work/`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Chemin relatif du fichier à écrire dans le répertoire de travail.",
                },
                "content": {
                    "type": "string",
                    "description": "Contenu textuel à écrire dans le fichier.",
                },
                "append": {
                    "type": "boolean",
                    "description": "Si True, ajoute le contenu à la fin du fichier sans l'écraser (défaut: False).",
                    "default": False,
                },
            },
            "required": ["file_path", "content"],
        },
    },
    {
        "name": "workspace_list_files",
        "description": "Liste les fichiers et dossiers dans le répertoire de travail sécurisé (`work/`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "subpath": {
                    "type": "string",
                    "description": "Sous-dossier optionnel à explorer dans le répertoire de travail (défaut: racine du workspace).",
                    "default": "",
                },
            },
        },
    },
]

MCP_RESOURCES_SCHEMA: List[Dict[str, Any]] = [
    {
        "uri": "moa-v1://config/topology",
        "name": "Configuration Topologie Google ADK Supreme MoA v1",
        "description": "Configuration JSON déclarative des 6 agents ADK, du Top 3 (>90.00) et du routeur sémantique.",
        "mimeType": "application/json",
    },
    {
        "uri": "moa-v1://epistemic/last-blackboard",
        "name": "Dernier État EpistemicBlackboard & DisjunctiveJTMS",
        "description": "Graphe de croyances JTMS et preuves ancrées lors de la dernière requête.",
        "mimeType": "application/json",
    },
]

MCP_PROMPTS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "iss_orbital_calculation_prompt",
        "description": "Question complète de mécanique orbitale ISS (+10 000 km et masse Terre / 2)",
        "arguments": [],
    },
    {
        "name": "moa_deep_audit_prompt",
        "description": "Modèle de prompt pour lancer une synthèse analytique ou architecturale",
        "arguments": [
            {"name": "topic", "description": "Sujet à analyser", "required": True}
        ],
    },
]


async def execute_mcp_tool(name: str, arguments: Dict[str, Any]) -> str:
    """Executes an MCP tool by name and returns the formatted string content."""
    global _LAST_OUTPUT_DICT
    engine = get_engine()

    if name == "ask_moa_supreme":
        prompt = str(arguments.get("prompt", "")).strip()
        refl_lvl = str(arguments.get("reflection_level", "NONE")).strip() or "NONE"
        if not prompt:
            return "Erreur: Le paramètre 'prompt' est requis."
        out = await engine.execute_async(prompt=prompt, reflection_level=refl_lvl)
        _LAST_OUTPUT_DICT = out.to_dict()
        meta_summary = {
            "routed_category": out.metadata.get("routed_category"),
            "adk_agent": out.metadata.get("adk_agent"),
            "reflection_level": out.metadata.get("reflection_level"),
            "passes_executed": out.metadata.get("passes_executed"),
            "latency_seconds": out.latency_seconds,
            "grounding_applied": out.metadata.get("grounding_applied"),
            "scientific_calc_applied": out.metadata.get("scientific_calc_applied"),
            "adk_sandbox_calc_applied": out.metadata.get("adk_sandbox_calc_applied"),
            "jtms_verified_nodes": out.metadata.get("jtms_verified_nodes"),
            "integrated_top3_architectures": out.metadata.get("integrated_top3_architectures"),
        }
        return (
            f"{out.final_text}\n\n"
            f"---\n"
            f"### 📊 Télémétrie MCP / Google ADK Supreme MoA\n"
            f"```json\n{json.dumps(meta_summary, indent=2, ensure_ascii=False)}\n```"
        )

    elif name == "adk_sandbox_code_calculator":
        problem = str(arguments.get("problem", "")).strip()
        custom_code = str(arguments.get("custom_python_code", "")).strip()
        if not problem and not custom_code:
            return "Erreur: Le paramètre 'problem' ou 'custom_python_code' est requis."
        return await asyncio.to_thread(adk_sandbox_code_calculator, problem, custom_code)

    elif name == "execute_top3_architecture":
        arch_id = str(arguments.get("architecture_id", "topo_cosci_02_edb_empirical_probe")).strip()
        prompt = str(arguments.get("prompt", "")).strip()
        refl_lvl = str(arguments.get("reflection_level", "NONE")).strip() or "NONE"
        if not prompt:
            return "Erreur: Le paramètre 'prompt' est requis."
        out = await engine.execute_async(
            prompt=prompt, architecture_id=arch_id, reflection_level=refl_lvl
        )
        _LAST_OUTPUT_DICT = out.to_dict()
        return (
            f"{out.final_text}\n\n"
            f"---\n"
            f"### 🏆 Exécution Directe Architecture Top-3 (`{out.architecture_tag}` | Réflexion : `{out.metadata.get('reflection_level')}`)\n"
            f"```json\n{json.dumps(out.metadata.get('top3_direct_execution') or {}, indent=2, ensure_ascii=False)}\n```"
        )

    elif name == "get_score_matrix_top_architectures":
        return json.dumps(
            {
                "architectures_exceeding_90": [
                    m for m in engine.score_matrix if m.get("exceeds_90")
                ],
                "top3_integrated_in_v1": [
                    m for m in engine.score_matrix if m.get("rank", 99) <= 3
                ],
                "full_matrix": engine.score_matrix,
            },
            indent=2,
            ensure_ascii=False,
        )

    elif name == "classify_intent_zero_regex":
        prompt = str(arguments.get("prompt", "")).strip()
        cat, lat_ms = await asyncio.to_thread(engine.classify_intent_semantic, prompt)
        return json.dumps(
            {
                "prompt": prompt,
                "routed_category": cat,
                "route_latency_ms": lat_ms,
                "assigned_adk_agent": f"google_adk_{cat.lower()}_agent",
                "zero_regex": True,
            },
            indent=2,
            ensure_ascii=False,
        )

    elif name == "scientific_orbital_calculator":
        query = str(arguments.get("query", "")).strip()
        return await asyncio.to_thread(scientific_orbital_calculator, query)

    elif name == "google_search_grounding":
        query = str(arguments.get("query", "")).strip()
        max_res = int(arguments.get("max_results", 3))
        return await asyncio.to_thread(google_search, query, max_res)

    elif name == "get_epistemic_jtms_status":
        if _LAST_OUTPUT_DICT:
            return json.dumps(
                _LAST_OUTPUT_DICT.get("metadata", {}).get("blackboard_summary", {}),
                indent=2,
                ensure_ascii=False,
            )
        if engine.last_blackboard:
            return json.dumps(engine.last_blackboard.to_summary_dict(), indent=2, ensure_ascii=False)
        return json.dumps({"status": "No deliberation recorded yet."}, indent=2)

    elif name == "workspace_read_file":
        file_path = str(arguments.get("file_path", "")).strip()
        if not file_path:
            return "Erreur: Le paramètre 'file_path' est requis."
        return await asyncio.to_thread(read_workspace_file, file_path)

    elif name == "workspace_write_file":
        file_path = str(arguments.get("file_path", "")).strip()
        content = str(arguments.get("content", ""))
        append = bool(arguments.get("append", False))
        if not file_path:
            return "Erreur: Le paramètre 'file_path' est requis."
        from .workspace_tool import append_workspace_file
        if append:
            return await asyncio.to_thread(append_workspace_file, file_path, content)
        return await asyncio.to_thread(write_workspace_file, file_path, content)

    elif name == "workspace_list_files":
        subpath = str(arguments.get("subpath", "")).strip()
        return await asyncio.to_thread(list_workspace_files, subpath)

    raise ValueError(f"Unknown MCP tool: {name}")


def create_stdio_mcp_server() -> MCPServer:
    """Builds the official `mcp.server.mcpserver.MCPServer` for stdio execution."""
    app = MCPServer(
        name="google-adk-supreme-moa-v1-mcp",
        instructions=(
            "Serveur MCP autonome v1 exposant l'architecture championne Google ADK Supreme MoA "
            "(6 agents spécialisés, DisjunctiveJTMS, EpistemicBlackboard, Grounding googleSearch "
            "et calculateur scientifique orbital)."
        ),
    )

    @app.tool()
    async def ask_moa_supreme(prompt: str) -> str:
        """Exécute l'architecture championne Google ADK Supreme MoA (v1) sur la question fournie."""
        return await execute_mcp_tool("ask_moa_supreme", {"prompt": prompt})

    @app.tool()
    async def classify_intent_zero_regex(prompt: str) -> str:
        """Classifie une requête dans l'une des 6 catégories MoA sans expression régulière."""
        return await execute_mcp_tool("classify_intent_zero_regex", {"prompt": prompt})

    @app.tool()
    async def run_scientific_orbital_calculator(query: str) -> str:
        """Recherche les constantes astrophysiques (NASA/CODATA) et résout les calculs orbitaux exacts."""
        return await execute_mcp_tool("scientific_orbital_calculator", {"query": query})

    @app.tool()
    async def google_search_grounding(query: str, max_results: int = 3) -> str:
        """Interroge Wikipedia et le Web pour ancrer factuellement les réponses."""
        return await execute_mcp_tool(
            "google_search_grounding", {"query": query, "max_results": max_results}
        )

    @app.tool()
    async def get_epistemic_jtms_status() -> str:
        """Retourne l'état du tableau noir EpistemicBlackboard et du graphe DisjunctiveJTMS."""
        return await execute_mcp_tool("get_epistemic_jtms_status", {})

    @app.resource("moa-v1://config/topology")
    def get_topology_config() -> str:
        engine = get_engine()
        return json.dumps(engine.config, indent=2, ensure_ascii=False)

    @app.resource("moa-v1://epistemic/last-blackboard")
    def get_last_blackboard() -> str:
        if _LAST_OUTPUT_DICT:
            return json.dumps(
                _LAST_OUTPUT_DICT.get("metadata", {}).get("blackboard_summary", {}),
                indent=2,
                ensure_ascii=False,
            )
        return "{}"

    return app


# ==============================================================================
# Streamable HTTP JSON-RPC 2.0 MCP Server (for Web UIs & Remote MCP Clients)
# ==============================================================================

async def handle_mcp_health(request: Request) -> JSONResponse:
    llama_ok = LlamaServerManager.check_health(DEFAULT_HOST, DEFAULT_PORT)
    return JSONResponse({
        "status": "ok",
        "server": "google-adk-supreme-moa-v1-mcp",
        "protocol": "MCP/2024-11-05 (Streamable HTTP JSON-RPC 2.0 + Stdio)",
        "tools_count": len(MCP_TOOLS_SCHEMA),
        "resources_count": len(MCP_RESOURCES_SCHEMA),
        "prompts_count": len(MCP_PROMPTS_SCHEMA),
        "llama_server_healthy": llama_ok,
    })


async def handle_mcp_jsonrpc(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception as e:
        return JSONResponse(
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {e}"}},
            status_code=400,
        )

    rpc_id = body.get("id")
    method = body.get("method", "")
    params = body.get("params") or {}

    if method == "initialize":
        return JSONResponse({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {
                    "name": "google-adk-supreme-moa-v1-mcp",
                    "version": "1.1.0",
                },
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                },
            },
        })

    if method in ("notifications/initialized", "ping"):
        return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": {}})

    if method == "tools/list":
        return JSONResponse({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {"tools": MCP_TOOLS_SCHEMA},
        })

    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            text_result = await execute_mcp_tool(tool_name, tool_args)
            return JSONResponse({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "content": [{"type": "text", "text": text_result}],
                    "isError": False,
                },
            })
        except Exception as e:
            return JSONResponse({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "content": [{"type": "text", "text": f"Tool execution error: {e}"}],
                    "isError": True,
                },
            })

    if method == "resources/list":
        return JSONResponse({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {"resources": MCP_RESOURCES_SCHEMA},
        })

    if method == "resources/read":
        uri = params.get("uri", "")
        engine = get_engine()
        if uri == "moa-v1://config/topology":
            txt = json.dumps(engine.config, indent=2, ensure_ascii=False)
        else:
            txt = json.dumps(
                (_LAST_OUTPUT_DICT or {}).get("metadata", {}).get("blackboard_summary", {}),
                indent=2,
                ensure_ascii=False,
            )
        return JSONResponse({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {
                "contents": [
                    {"uri": uri, "mimeType": "application/json", "text": txt}
                ]
            },
        })

    if method == "prompts/list":
        return JSONResponse({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {"prompts": MCP_PROMPTS_SCHEMA},
        })

    if method == "prompts/get":
        p_name = params.get("name", "")
        if p_name == "iss_orbital_calculation_prompt":
            p_text = (
                "Combien de temps mets l'ISS a faire le tour de la terre si elle etait 10000 km "
                "plus elignee de la terre et la terre avait une masse 2 fois moins elevee que celle "
                "actuelle ? Ne repond pas tant que tu n'as pas la reponse exacte. Va chercher la "
                "donnee qu'il te manque. Explique ta reponse en detail avec le detail des calculs."
            )
        else:
            topic = (params.get("arguments") or {}).get("topic", "Architecture distribuée")
            p_text = f"Réalise une synthèse approfondie et structurée sur : {topic}"
        return JSONResponse({
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {
                "description": f"Prompt MCP: {p_name}",
                "messages": [
                    {"role": "user", "content": {"type": "text", "text": p_text}}
                ],
            },
        })

    return JSONResponse({
        "jsonrpc": "2.0",
        "id": rpc_id,
        "error": {"code": -32601, "message": f"MCP method not found: {method}"},
    })


def create_http_mcp_app() -> Starlette:
    routes = [
        Route("/health", handle_mcp_health, methods=["GET"]),
        Route("/mcp", handle_mcp_jsonrpc, methods=["POST"]),
        Route("/", handle_mcp_jsonrpc, methods=["POST"]),
    ]
    app = Starlette(routes=routes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


async def dispatch_mcp_rpc_dict(body: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rpc_id = body.get("id")
    method = body.get("method", "")
    params = body.get("params") or {}

    if method.startswith("notifications/"):
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                },
                "serverInfo": {
                    "name": "google-adk-supreme-moa-v1-mcp",
                    "version": "1.1.0",
                },
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": rpc_id, "result": {}}

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {"tools": MCP_TOOLS_SCHEMA},
        }

    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            text_result = await execute_mcp_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "content": [{"type": "text", "text": text_result}],
                    "isError": False,
                },
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "content": [{"type": "text", "text": f"Tool execution error: {e}"}],
                    "isError": True,
                },
            }

    if method == "resources/list":
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {"resources": MCP_RESOURCES_SCHEMA},
        }

    if method == "resources/read":
        uri = params.get("uri", "")
        engine = get_engine()
        if uri == "moa-v1://config/topology":
            txt = json.dumps(engine.config, indent=2, ensure_ascii=False)
        else:
            txt = json.dumps(
                (_LAST_OUTPUT_DICT or {}).get("metadata", {}).get("blackboard_summary", {}),
                indent=2,
                ensure_ascii=False,
            )
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {
                "contents": [
                    {"uri": uri, "mimeType": "application/json", "text": txt}
                ]
            },
        }

    if method == "prompts/list":
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {"prompts": MCP_PROMPTS_SCHEMA},
        }

    if method == "prompts/get":
        p_name = params.get("name", "")
        if p_name == "iss_orbital_calculation_prompt":
            p_text = (
                "Combien de temps mets l'ISS a faire le tour de la terre si elle etait 10000 km "
                "plus elignee de la terre et la terre avait une masse 2 fois moins elevee que celle "
                "actuelle ? Ne repond pas tant que tu n'as pas la reponse exacte. Va chercher la "
                "donnee qu'il te manque. Explique ta reponse en detail avec le detail des calculs."
            )
        else:
            topic = (params.get("arguments") or {}).get("topic", "Architecture distribuée")
            p_text = f"Réalise une synthèse approfondie et structurée sur : {topic}"
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {
                "description": f"Prompt MCP: {p_name}",
                "messages": [
                    {"role": "user", "content": {"type": "text", "text": p_text}}
                ],
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": rpc_id,
        "error": {"code": -32601, "message": f"MCP method not found: {method}"},
    }


async def run_stdio_jsonrpc_loop() -> None:
    """Processes JSON-RPC 2.0 messages over stdin/stdout without cancelling in-flight requests on EOF."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
        except Exception as e:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {e}"},
            }
            sys.stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue

        resp = await dispatch_mcp_rpc_dict(body)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Google ADK Supreme MoA v1 — MCP Server")
    parser.add_argument(
        "--stdio",
        action="store_true",
        help="Run MCP Server over standard input/output (stdio JSON-RPC).",
    )
    parser.add_argument(
        "--http",
        action="store_true",
        help="Run Streamable HTTP JSON-RPC 2.0 MCP Server.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("MCP_HOST", "127.0.0.1"),
        help="HTTP bind host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MCP_PORT", "8005")),
        help="HTTP bind port (default: 8005)",
    )
    args = parser.parse_args()

    if args.http:
        import uvicorn

        LlamaServerManager.ensure_server_running()
        app = create_http_mcp_app()
        print(f"🔌 [MoA v1 MCP HTTP Server] Listening on http://{args.host}:{args.port}/mcp")
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    else:
        asyncio.run(run_stdio_jsonrpc_loop())


if __name__ == "__main__":
    main()
