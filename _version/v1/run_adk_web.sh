#!/usr/bin/env bash
# ==============================================================================
# Google ADK Supreme MoA (v1) — Official `adk web` Launcher
# ==============================================================================
# Usage:
#   ./run_adk_web.sh [--port 8020]
# ==============================================================================

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/run_moa_a2a.sh" --adk-web "$@"
