#!/bin/bash
# ==============================================================================
# Script de lancement du Benchmark des 30 Combinatoires de Modèles & Prompts
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p output

DEFAULT_BACKEND="hybrid"
DEFAULT_OUTPUT="output/rapport_benchmark_30_combinatoires_modeles_prompts.md"

BACKEND="${1:-$DEFAULT_BACKEND}"
OUTPUT_FILE="${2:-$DEFAULT_OUTPUT}"

echo "=============================================================================="
echo "🔬 LANCEMENT DU BENCHMARK DES 30 COMBINATOIRES MULTI-AGENTS"
echo "=============================================================================="
echo "⚡ Backend     : $BACKEND"
echo "💾 Fichier     : $OUTPUT_FILE"
echo "=============================================================================="

uv run python run_30_benchmark.py \
    --backend "$BACKEND" \
    --output "$OUTPUT_FILE"

echo ""
echo "✅ Benchmark terminé avec succès !"
echo "📄 Rapport disponible dans : $OUTPUT_FILE"
