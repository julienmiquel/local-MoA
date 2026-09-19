#!/usr/bin/env bash
# ==============================================================================
# Script d'Orchestration Qwen 3.8 27B : Téléchargement & Benchmarks (50 & 808)
# ==============================================================================
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

PYTHON="$DIR/.venv/bin/python"
if [ ! -f "$PYTHON" ]; then
    PYTHON="python3"
fi

MODEL_TAG="qwen3.8:27b-q4_K_M"

function show_menu() {
    echo "================================================================="
    echo "🤖 ORCHESTRATEUR QWEN 3.8 27B (Apple M4 Pro / Metal)"
    echo "================================================================="
    echo "1) Télécharger le modèle ($MODEL_TAG, ~16 Go) & Smoke Test"
    echo "2) Lancer le benchmark intermédiaire sur 50 prompts"
    echo "3) Lancer le benchmark complet sur 808 prompts"
    echo "4) Enchaîner Téléchargement + 50 Prompts"
    echo "5) Enchaîner Téléchargement + 808 Prompts"
    echo "q) Quitter"
    echo "================================================================="
    read -p "Sélectionnez une option [1-5 / q] : " choice
    case "$choice" in
        1) download_model ;;
        2) run_50 ;;
        3) run_808 ;;
        4) download_model && run_50 ;;
        5) download_model && run_808 ;;
        q|Q) echo "Sortie."; exit 0 ;;
        *) echo "Option invalide."; exit 1 ;;
    esac
}

function download_model() {
    echo ""
    echo ">>> [1/3] Téléchargement et enregistrement de $MODEL_TAG..."
    $PYTHON download_qwen3_8.py --model "$MODEL_TAG"
}

function run_50() {
    echo ""
    echo ">>> [2/3] Exécution du benchmark 50 prompts..."
    $PYTHON run_benchmark_qwen3_8.py --model "$MODEL_TAG" --prompts 50
}

function run_808() {
    echo ""
    echo ">>> [3/3] Exécution du benchmark complet 808 prompts..."
    $PYTHON run_benchmark_qwen3_8.py --model "$MODEL_TAG" --prompts 808
}

# Mode ligne de commande direct
case "$1" in
    download)
        download_model
        ;;
    test50)
        run_50
        ;;
    test808)
        run_808
        ;;
    all50)
        download_model
        run_50
        ;;
    all808)
        download_model
        run_808
        ;;
    "")
        show_menu
        ;;
    *)
        echo "Usage: $0 [download|test50|test808|all50|all808]"
        exit 1
        ;;
esac
