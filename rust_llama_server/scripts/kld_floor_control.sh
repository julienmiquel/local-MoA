#!/bin/zsh
# Minimal-perturbation control for the Gemma-4 KLD gate: requantize ONLY blk.0.ffn_down (6 MiB, Q8_0 -> Q5_1) and
# measure KLD / top-1 on the dev and holdout chat texts; then the smallest "real" move (token_embd Q6_K) on holdout.
set -euo pipefail
B="$HOME/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF/blobs/34c746b1d50ab813e29cd46c4796e3f43c741901a582f93a67b55b9fc9687b35"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="$ROOT/llama.cpp/build/bin"; W="$ROOT/models/gguf/_climb"; T="$W/texts"
export LLAMA_PERPLEXITY_PARSE_SPECIAL=1
PPL=(-c 512 --chunks 32 -b 2048 -ngl 99)
COMMON=(--allow-requantize --token-embedding-type q8_0 --tensor-type 'attn_(q|output)\.weight=q8_0' --tensor-type 'attn_(k|v)\.weight=q8_0'
        --tensor-type 'ffn_(gate|up)\.weight=q8_0' --tensor-type 'blk\.29\.ffn_down_exps=q8_0' --tensor-type 'ffn_down_exps=q5_1' --tensor-type 'ffn_gate_up_exps=q4_k')
kld() { "$BIN/llama-perplexity" -m "$1" -f "$2" "${PPL[@]}" --kl-divergence-base "$3" --kl-divergence 2>&1 | grep -E 'Mean +KLD|Median +KLD|99.0% +KLD|Same top p'; }
base() { [[ -f "$2" ]] || "$BIN/llama-perplexity" -m "$B" -f "$1" "${PPL[@]}" --kl-divergence-base "$2" >/dev/null 2>&1; }

echo "=== control 1: ONLY blk.0.ffn_down Q8_0 -> Q5_1 (6 MiB) ==="
rm -f "$W/candidate.gguf"
"$BIN/llama-quantize" "${COMMON[@]}" --tensor-type 'blk\.0\.ffn_down\.weight=q5_1' --tensor-type 'ffn_down\.weight=q8_0' "$B" "$W/candidate.gguf" Q4_K_M 2>&1 | grep -E 'quant size|applying manual override.*blk\.0\.ffn_down\.weight' | head -3
base "$T/dev_chat.txt" "$W/dev_base.kld"
echo "--- dev_chat ---";      kld "$W/candidate.gguf" "$T/dev_chat.txt" "$W/dev_base.kld"
rm -f "$W/dev_base.kld"
base "$T/holdout_chat.txt" "$W/holdout_base.kld"
echo "--- holdout_chat ---";  kld "$W/candidate.gguf" "$T/holdout_chat.txt" "$W/holdout_base.kld"

echo "=== control 2: token_embd Q6_K (probe E) on holdout_chat ==="
rm -f "$W/candidate.gguf"
"$BIN/llama-quantize" "${COMMON[@]}" --token-embedding-type q6_k --tensor-type 'ffn_down\.weight=q8_0' "$B" "$W/candidate.gguf" Q4_K_M 2>&1 | grep -E 'quant size'
echo "--- holdout_chat ---";  kld "$W/candidate.gguf" "$T/holdout_chat.txt" "$W/holdout_base.kld"
rm -f "$W/candidate.gguf" "$W/holdout_base.kld"
echo "done"
