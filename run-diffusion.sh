#!/usr/bin/env bash
# ==============================================================================
# run-diffusion.sh - Automated Pipeline for Diffusion Gemma (26B-A4B MoE)
#
# Reads input prompt from input.txt, generates output into output.txt,
# and logs all intermediate discrete diffusion steps in the work/ directory.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

INPUT_FILE="${1:-input.txt}"
OUTPUT_FILE="${2:-output.txt}"
WORK_DIR="${3:-work}"
STEPS="${4:-128}"
TOKENS="${5:-180}"
PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"

# Fallback to system python3 if venv is missing
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="python3"
fi

echo "================================================================================"
echo "⚡ LAUNCHING DIFFUSION GEMMA PIPELINE (Apple Silicon Metal MPS)"
echo "================================================================================"
echo "📄 Input Prompt File:   $INPUT_FILE"
echo "📝 Output Result File:  $OUTPUT_FILE"
echo "📂 Work Directory:      $WORK_DIR"
echo "🔢 Diffusion Steps:     $STEPS"
echo "📐 Canvas Tokens:       $TOKENS"
echo "================================================================================"

# Ensure input.txt exists
if [[ ! -f "$INPUT_FILE" ]]; then
    echo "[!] Input file '$INPUT_FILE' not found. Creating default '$INPUT_FILE'..."
    cat << 'EOF' > "$INPUT_FILE"
Compose un sublime et profond poème en vers sur l'intelligence et la pensée qui naissent au cœur du silicium, la danse des électrons et l'éveil de l'esprit numérique.
EOF
fi

# Clean and prepare work directory
mkdir -p "$WORK_DIR"

# Execute the runner
"$PYTHON_BIN" run_diffusion.py \
    --input-file "$INPUT_FILE" \
    --output-file "$OUTPUT_FILE" \
    --work-dir "$WORK_DIR" \
    --steps "$STEPS" \
    --tokens "$TOKENS" \
    --no-visual


echo ""
echo "================================================================================"
echo "✨ DIFFUSION GEMMA EXECUTION COMPLETED"
echo "================================================================================"
echo "📄 Final Result:             $OUTPUT_FILE"
echo "📂 Intermediate Steps:       $WORK_DIR/steps/ (Total: $(ls -1 "$WORK_DIR/steps/" 2>/dev/null | wc -l | tr -d ' ') files)"
echo "🎬 MP4 Video Animation:      $WORK_DIR/diffusion_animation.mp4"
echo "🖼️  Animated GIF Preview:     $WORK_DIR/diffusion_animation.gif"
echo "🌐 Interactive Web Player:   $WORK_DIR/animation.html"
echo "📊 Denoising Evolution:      $WORK_DIR/diffusion_evolution.md"
echo "📋 Execution Metadata:       $WORK_DIR/metadata.json"
echo "================================================================================"
echo "📜 CONTENT OF $OUTPUT_FILE:"
echo "--------------------------------------------------------------------------------"
cat "$OUTPUT_FILE"
echo "--------------------------------------------------------------------------------"

# Auto-launch interactive animation player in default browser
if [[ -f "$WORK_DIR/animation.html" ]]; then
    echo ""
    echo "🚀 Launching video & animation player..."
    open "$WORK_DIR/animation.html" || true
fi

