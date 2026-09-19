#!/usr/bin/env bash
# ==============================================================================
# Universal A2A Web Studio — Launcher Script
# ==============================================================================
# Lance l'interface graphique Web permettant d'interroger `_version/v1`
# (http://127.0.0.1:8000) ou n'importe quel autre serveur A2A compatible.
#
# Usage :
#   ./run_ui.sh [--port 8090]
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

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/ui_server.py" "$@"
