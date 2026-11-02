#!/bin/zsh
# KL-divergence gate between an original GGUF and a candidate (same function the climb driver uses).
#   kld_eval.sh <original.gguf> <candidate.gguf> <text.txt> [chunks=16] [ctx=512] [base.kld=/tmp/kld_base.kld]
# Prints mean KLD ± sem, top-1 agreement, PPL ratio. The base log-prob file is reused if it already exists
# (regenerate it when the text or the original changes); delete it yourself when done (134 MiB per 512-chunk).
set -euo pipefail
ORIG="$1"; CAND="$2"; TEXT="$3"; CHUNKS="${4:-16}"; CTX="${5:-512}"; BASE="${6:-/tmp/kld_base.kld}"
BIN="$(cd "$(dirname "$0")/../.." && pwd)/llama.cpp/build/bin"
COMMON=(-f "$TEXT" -c "$CTX" --chunks "$CHUNKS" -b 2048 -ngl 99)
if [[ ! -f "$BASE" ]]; then
  echo "[kld_eval] saving base log-probs of $(basename "$ORIG") -> $BASE" >&2
  "$BIN/llama-perplexity" -m "$ORIG" "${COMMON[@]}" --kl-divergence-base "$BASE" > /dev/null 2>&1
fi
"$BIN/llama-perplexity" -m "$CAND" "${COMMON[@]}" --kl-divergence-base "$BASE" --kl-divergence 2>&1 \
  | grep -E 'Mean +KLD|99\.0% +KLD|Maximum KLD|Same top p|Mean PPL\(Q\)/PPL\(base\)|Mean PPL\(Q\) |Mean PPL\(base\)|RMS'
