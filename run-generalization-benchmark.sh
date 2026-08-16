#!/bin/bash
# ==============================================================================
# Script de lancement du Benchmark de Généralisation & Stabilité Cross-Tâches
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p output

DEFAULT_BACKEND="hybrid"
DEFAULT_OUTPUT="output/rapport_generalisation_stabilite_benchmark_multi_taches.md"
DEFAULT_TOPOLOGIES="all"

BACKEND="${1:-$DEFAULT_BACKEND}"
OUTPUT_FILE="${2:-$DEFAULT_OUTPUT}"
TOPOLOGIES="${3:-$DEFAULT_TOPOLOGIES}"

echo "=============================================================================="
echo "🔬 LANCEMENT DU BENCHMARK DE GÉNÉRALISATION CROSS-TÂCHES"
echo "=============================================================================="
echo "⚡ Backend     : $BACKEND"
echo "💾 Fichier     : $OUTPUT_FILE"
echo "🎯 Topologies  : $TOPOLOGIES"
echo "=============================================================================="

uv run python run_multi_task_generalization_benchmark.py \
    --backend "$BACKEND" \
    --output "$OUTPUT_FILE" \
    --topologies "$TOPOLOGIES"

echo ""
echo "✅ Benchmark de généralisation terminé avec succès !"
echo "📄 Rapport disponible dans : $OUTPUT_FILE"
