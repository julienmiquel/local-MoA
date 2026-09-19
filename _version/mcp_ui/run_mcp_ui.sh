#!/usr/bin/env bash
# ==============================================================================
# Universal Multi-MCP Explorer UI — Launcher Script
# ==============================================================================
# Usage :
#   ./run_mcp_ui.sh [--port 8091]
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
elif [[ -x "${WORKSPACE_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${WORKSPACE_ROOT}/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/mcp_ui_server.py" "$@"
