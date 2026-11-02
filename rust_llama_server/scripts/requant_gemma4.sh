#!/bin/zsh
# Re-quantize the gemma-4 26B-A4B UD-Q4_K_M GGUF with a named recipe (A | B | C) or an explicit state id of the
# climb (e.g. E6k-A5k-K6k-F5k-D51-X4nl-G4k). Always prints the --dry-run size first; experts' gate_up (85 % of the
# file) are copied verbatim because their target type equals their current type.
#   requant_gemma4.sh <in.gguf> <out.gguf> <A|B|C|state-id>
set -euo pipefail
IN="$1"; OUT="$2"; RECIPE="${3:-B}"
BIN="$(cd "$(dirname "$0")/../.." && pwd)/llama.cpp/build/bin"

typeset -A E A K F D X G
case "$RECIPE" in
  A) E=q6_k; A=q6_k; K=q6_k; F=q6_k; D=q8_0; X=q5_1;  G=q4_k ;;
  B) E=q6_k; A=q5_k; K=q5_k; F=q5_k; D=q5_1; X=iq4_nl; G=q4_k ;;
  C) E=q5_k; A=q4_k; K=q4_k; F=q4_k; D=iq4_nl; X=iq4_nl; G=q4_k ;;
  *)
    # state id of quant_hill_climb.py : <Key><short>-... with short in {8,6k,5k,4k,51,50,4nl,4xs,3k}
    typeset -A LONG; LONG=(8 q8_0 6k q6_k 5k q5_k 4k q4_k 51 q5_1 50 q5_0 4nl iq4_nl 4xs iq4_xs 3k q3_k)
    for tok in ${(s:-:)RECIPE}; do
      key="${tok[1,1]}"; short="${tok[2,-1]}"; t="${LONG[$short]:-}"
      [[ -z "$t" ]] && { echo "unknown type token '$tok' in '$RECIPE'" >&2; exit 2; }
      case "$key" in E) E=$t;; A) A=$t;; K) K=$t;; F) F=$t;; D) D=$t;; X) X=$t;; G) G=$t;; *) echo "unknown coordinate '$key'" >&2; exit 2;; esac
    done
    ;;
esac

ARGS=(--allow-requantize
  --token-embedding-type "$E"
  --tensor-type "attn_(q|output)\.weight=$A"
  --tensor-type "attn_(k|v)\.weight=$K"
  --tensor-type "ffn_(gate|up)\.weight=$F"
  --tensor-type "ffn_down\.weight=$D"
  --tensor-type "blk\.29\.ffn_down_exps=q8_0"
  --tensor-type "ffn_down_exps=$X"
  --tensor-type "ffn_gate_up_exps=$G")
echo "[requant] recipe=$RECIPE  E=$E A=$A K=$K F=$F D=$D X=$X G=$G" >&2
"$BIN/llama-quantize" --dry-run "${ARGS[@]}" "$IN" "$OUT" Q4_K_M 2>&1 | grep -E 'model size|quant size' >&2
"$BIN/llama-quantize" "${ARGS[@]}" "$IN" "$OUT" Q4_K_M 2>&1 | grep -E 'quant size|quantize time|total time' >&2
ls -la "$OUT"
