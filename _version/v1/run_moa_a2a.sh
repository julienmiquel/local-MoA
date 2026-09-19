#!/usr/bin/env bash
# ==============================================================================
# Google ADK Supreme MoA (v1) — Unified Launcher (A2A + MCP + ADK Web)
# ==============================================================================
# Modes d'utilisation :
#   ./run_moa_a2a.sh --serve [--port 8000]       # Démarre le serveur A2A HTTP JSON-RPC 2.0
#   ./run_moa_a2a.sh --ask "Votre question"      # Interroge le service en protocole A2A
#   ./run_moa_a2a.sh --card                      # Affiche l'AgentCard A2A (JSON)
#   ./run_moa_a2a.sh --mcp-stdio                 # Démarre le serveur MCP sur Stdio
#   ./run_moa_a2a.sh --mcp-http [--port 8005]    # Démarre le serveur MCP Streamable HTTP JSON-RPC
#   ./run_moa_a2a.sh --adk-web [--port 8020]     # Démarre l'interface officielle `adk web` sur v1
#   ./run_moa_a2a.sh --stop                      # Arrête llama-server et libère la RAM/VRAM
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
    ADK_BIN="${SCRIPT_DIR}/.venv/bin/adk"
elif [[ -x "${WORKSPACE_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${WORKSPACE_ROOT}/.venv/bin/python"
    ADK_BIN="${WORKSPACE_ROOT}/.venv/bin/adk"
else
    PYTHON_BIN="$(command -v python3)"
    ADK_BIN="$(command -v adk || true)"
fi

export PYTHONPATH="${SCRIPT_DIR}"

free_port_if_in_use() {
    local target_port="$1"
    local existing_pids
    existing_pids="$(lsof -ti "tcp:${target_port}" 2>/dev/null || true)"
    if [[ -n "${existing_pids}" ]]; then
        echo "♻️  Libération automatique du port ${target_port} (arrêt de l'instance précédente : PID ${existing_pids})..."
        kill -9 ${existing_pids} 2>/dev/null || true
        sleep 0.5
    fi
}

extract_port_arg() {
    local default_port="$1"
    shift
    local p="${default_port}"
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == "--port" && $# -ge 2 ]]; then
            p="$2"
            break
        fi
        shift
    done
    echo "${p}"
}

if [[ $# -eq 0 ]]; then
    free_port_if_in_use "8000"
    exec "${PYTHON_BIN}" -m moa_engine.a2a_server --serve
fi

case "$1" in
    --serve)
        TARGET_PORT="$(extract_port_arg "8000" "$@")"
        free_port_if_in_use "${TARGET_PORT}"
        exec "${PYTHON_BIN}" -m moa_engine.a2a_server "$@"
        ;;
    --mcp-stdio)
        shift
        exec "${PYTHON_BIN}" -m moa_engine.mcp_server --stdio "$@"
        ;;
    --mcp-http)
        shift
        TARGET_PORT="$(extract_port_arg "8005" "$@")"
        free_port_if_in_use "${TARGET_PORT}"
        exec "${PYTHON_BIN}" -m moa_engine.mcp_server --http "$@"
        ;;
    --adk-web)
        shift
        PORT_ARG="8020"
        if [[ $# -ge 2 && "$1" == "--port" ]]; then
            PORT_ARG="$2"
            shift 2
        fi
        free_port_if_in_use "${PORT_ARG}"
        # Ensure native llama-server is running before launching adk web
        "${PYTHON_BIN}" -c "from moa_engine.llama_server import LlamaServerManager; LlamaServerManager.ensure_server_running()"
        "${ADK_BIN}" telemetry disable >/dev/null 2>&1 || true
        echo "🌐 Démarrage de Google ADK Web UI (adk web) sur http://127.0.0.1:${PORT_ARG} (Agent: moa_engine)"
        exec "${ADK_BIN}" web --host 127.0.0.1 --port "${PORT_ARG}" "${SCRIPT_DIR}" "$@"
        ;;
    *)
        exec "${PYTHON_BIN}" -m moa_engine.a2a_server "$@"
        ;;
esac
