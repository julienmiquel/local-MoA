#!/bin/bash
# ==============================================================================
# Script de lancement simplifié pour le Système Multi-Agents Google ADK Local LLM
# ==============================================================================

set -e

# Se positionner dans le répertoire du script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Créer le répertoire de sortie s'il n'existe pas
mkdir -p output

# Valeurs par défaut
DEFAULT_QUERY="Comment les agents peuvent-ils reflechir plus efficacement ?"
DEFAULT_NODES=5
DEFAULT_BACKEND="ollama"
DEFAULT_OUTPUT="output/agents_reflection_report_$(date +%Y%m%d_%H%M%S).md"

QUERY="${1:-$DEFAULT_QUERY}"
NODES="${2:-$DEFAULT_NODES}"
BACKEND="${3:-$DEFAULT_BACKEND}"
OUTPUT_FILE="${4:-$DEFAULT_OUTPUT}"

echo "=============================================================================="
echo "🚀 LANCEMENT MULTI-AGENTS GOOGLE ADK (LLM LOCAUX RÉELS)"
echo "=============================================================================="
echo "📝 Requête        : $QUERY"
echo "👥 Nombre d'agents: $NODES"
echo "⚡ Backend        : $BACKEND"
echo "💾 Fichier sortie : $OUTPUT_FILE"
echo "=============================================================================="

# Exécution avec uv et python dans l'environnement virtuel
uv run python main_adk.py \
    --query "$QUERY" \
    --nodes "$NODES" \
    --backend "$BACKEND" \
    --save-report "$OUTPUT_FILE"

echo ""
echo "✅ Délibération terminée avec succès !"
echo "📄 Rapport complet sauvegardé dans : $OUTPUT_FILE"
