#!/usr/bin/env bash
# ==============================================================================
# Google ADK Supreme MoA (v1) — Dedicated MCP Server Launcher
# ==============================================================================
# Usage:
#   ./run_mcp.sh --stdio                # Mode Stdio JSON-RPC (Claude Desktop / IDE)
#   ./run_mcp.sh --http [--port 8005]   # Mode Streamable HTTP JSON-RPC 2.0 (par défaut)
# ==============================================================================

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -eq 0 ]]; then
    exec "${SCRIPT_DIR}/run_moa_a2a.sh" --mcp-http --port 8005
elif [[ "$1" == "--stdio" ]]; then
    shift
    exec "${SCRIPT_DIR}/run_moa_a2a.sh" --mcp-stdio "$@"
elif [[ "$1" == "--http" ]]; then
    shift
    exec "${SCRIPT_DIR}/run_moa_a2a.sh" --mcp-http "$@"
else
    exec "${SCRIPT_DIR}/run_moa_a2a.sh" --mcp-http "$@"
fi
