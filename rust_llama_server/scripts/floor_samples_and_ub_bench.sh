#!/bin/zsh
# Two more floor samples (independent single-tensor perturbations) to estimate the spread of the routing-flip floor
# on the dev chat text, then the llama-bench -ub experiment on the ORIGINAL model (pp2048 at 512/1024/2048, tg128).
set -euo pipefail
B="$HOME/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF/blobs/34c746b1d50ab813e29cd46c4796e3f43c741901a582f93a67b55b9fc9687b35"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="$ROOT/llama.cpp/build/bin"; W="$ROOT/models/gguf/_climb"; T="$W/texts"
export LLAMA_PERPLEXITY_PARSE_SPECIAL=1
PPL=(-c 512 --chunks 32 -b 2048 -ngl 99)
COMMON=(--allow-requantize --token-embedding-type q8_0 --tensor-type 'attn_(q|output)\.weight=q8_0' --tensor-type 'attn_(k|v)\.weight=q8_0'
        --tensor-type 'ffn_(gate|up)\.weight=q8_0' --tensor-type 'blk\.29\.ffn_down_exps=q8_0' --tensor-type 'ffn_down_exps=q5_1' --tensor-type 'ffn_gate_up_exps=q4_k')
kld() { "$BIN/llama-perplexity" -m "$1" -f "$2" "${PPL[@]}" --kl-divergence-base "$3" --kl-divergence 2>&1 | grep -E 'Mean +KLD|Median +KLD|Same top p'; }
[[ -f "$W/dev_base.kld" ]] || "$BIN/llama-perplexity" -m "$B" -f "$T/dev_chat.txt" "${PPL[@]}" --kl-divergence-base "$W/dev_base.kld" >/dev/null 2>&1
for L in 15 29; do
  echo "=== floor sample: ONLY blk.$L.ffn_down Q8_0 -> Q5_1 (6 MiB), dev_chat ==="
  rm -f "$W/candidate.gguf"
  "$BIN/llama-quantize" "${COMMON[@]}" --tensor-type "blk\\.$L\\.ffn_down\\.weight=q5_1" --tensor-type 'ffn_down\.weight=q8_0' "$B" "$W/candidate.gguf" Q4_K_M 2>&1 | grep -E 'quant size'
  kld "$W/candidate.gguf" "$T/dev_chat.txt" "$W/dev_base.kld"
done
rm -f "$W/candidate.gguf"
echo "=== llama-bench, ORIGINAL model: pp2048 @ ub 512/1024/2048, tg128 (fa, q8_0 KV, 3 reps) ==="
"$BIN/llama-bench" -m "$B" -p 2048 -n 128 -ub 512,1024,2048 -fa 1 -ctk q8_0 -ctv q8_0 -r 3 -o md 2>/dev/null
echo "done"
