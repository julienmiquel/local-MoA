#!/bin/bash
# ==============================================================================
# Script de lancement pour l'Intelligence Collective des Agents (Google ADK)
# Génère le Traité Scientifique sur la supériorité des Workflows Multi-Modèles
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p output

DEFAULT_NODES=5
DEFAULT_BACKEND="hybrid"
DEFAULT_OUTPUT="output/traite_intelligence_collective_multi_agents.md"

NODES="${1:-$DEFAULT_NODES}"
BACKEND="${2:-$DEFAULT_BACKEND}"
OUTPUT_FILE="${3:-$DEFAULT_OUTPUT}"

echo "=============================================================================="
echo "🏛️  LANCEMENT COLLECTIVE AGENTS : GÉNÉRATION DU TRAITÉ SCIENTIFIQUE"
echo "=============================================================================="
echo "👥 Nœuds participants: $NODES"
echo "⚡ Backend           : $BACKEND"
echo "💾 Destination       : $OUTPUT_FILE"
echo "=============================================================================="

uv run python generate_treatise.py \
    --nodes "$NODES" \
    --backend "$BACKEND" \
    --output "$OUTPUT_FILE"

echo ""
echo "✅ Traité académique complet disponible dans : $OUTPUT_FILE"
