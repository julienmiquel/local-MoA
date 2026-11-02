#!/bin/zsh
# Raw-engine A/B with llama-bench: prompt processing (pp2048) at several micro-batch sizes and token generation
# (tg128), flash attention + q8_0 KV like the server. Markdown table on stdout, JSON next to it if OUT_JSON is set.
#   bench_ab.sh <model1.gguf> [model2.gguf ...]
# Env: UB="512,1024,2048" (micro-batches), PP=2048, TG=128, REPS=3, OUT_JSON=<path>
set -euo pipefail
BIN="$(cd "$(dirname "$0")/../.." && pwd)/llama.cpp/build/bin"
UB="${UB:-512,1024,2048}"; PP="${PP:-2048}"; TG="${TG:-128}"; REPS="${REPS:-3}"
if pgrep -fl 'llama-server|llama-perplexity' >/dev/null 2>&1; then
  echo "[bench_ab] other llama processes are running; results would be noise. Stop them first." >&2
  exit 2
fi
ARGS=()
for m in "$@"; do ARGS+=(-m "$m"); done
"$BIN/llama-bench" "${ARGS[@]}" -p "$PP" -n "$TG" -ub "$UB" -fa 1 -ctk q8_0 -ctv q8_0 -r "$REPS" -o md
if [[ -n "${OUT_JSON:-}" ]]; then
  "$BIN/llama-bench" "${ARGS[@]}" -p "$PP" -n "$TG" -ub "$UB" -fa 1 -ctk q8_0 -ctv q8_0 -r "$REPS" -o json > "$OUT_JSON"
  echo "[bench_ab] json -> $OUT_JSON" >&2
fi
