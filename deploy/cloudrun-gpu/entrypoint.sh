#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8080}"
GCS_MOUNT="${GCS_MOUNT:-/mnt/gcs}"
MODELS_DIR="/app/models/gguf"
TRACE_DIR="/app/output/traces/llama_server_rs"
USPACE_CACHE_DIR="${MODELS_DIR}/.uspace_cache"

mkdir -p "${MODELS_DIR}" "${TRACE_DIR}"

# Wire Cloud Run GCS FUSE mount if present
if [ -d "${GCS_MOUNT}" ]; then
  if [ -d "${GCS_MOUNT}/gguf" ]; then
    for f in "${GCS_MOUNT}/gguf"/*.gguf; do
      [ -f "${f}" ] || continue
      ln -sf "${f}" "${MODELS_DIR}/$(basename "${f}")"
    done
    # Ensure canonical alias gemma4_26b-a4b.gguf exists
    if [ ! -e "${MODELS_DIR}/gemma4_26b-a4b.gguf" ]; then
      for f in "${GCS_MOUNT}/gguf"/*gemma*4*26B*.gguf "${GCS_MOUNT}/gguf"/*gemma4*.gguf; do
        if [ -f "${f}" ]; then
          ln -sf "${f}" "${MODELS_DIR}/gemma4_26b-a4b.gguf"
          break
        fi
      done
    fi
    mkdir -p "${GCS_MOUNT}/gguf/.uspace_cache" 2>/dev/null || true
    USPACE_CACHE_DIR="${GCS_MOUNT}/gguf/.uspace_cache"
  fi

  if [ -d "${GCS_MOUNT}/refusal_lora_store" ]; then
    rm -rf /app/models/refusal_lora_store
    ln -sfn "${GCS_MOUNT}/refusal_lora_store" /app/models/refusal_lora_store
  fi

  if [ -d "${GCS_MOUNT}/traces/llama_server_rs" ]; then
    TRACE_DIR="${GCS_MOUNT}/traces/llama_server_rs"
  elif [ -d "${GCS_MOUNT}/traces" ]; then
    mkdir -p "${GCS_MOUNT}/traces/llama_server_rs" 2>/dev/null || true
    TRACE_DIR="${GCS_MOUNT}/traces/llama_server_rs"
  fi
fi

mkdir -p "${USPACE_CACHE_DIR}" "${TRACE_DIR}" /app/models/refusal_lora_store/adapters

EXTRA_ARGS=()
if [ -f /app/models/refusal_lora_store/adapters/antiref_locksport_v2.gguf ]; then
  EXTRA_ARGS+=(--lora "antiref_locksport=/app/models/refusal_lora_store/adapters/antiref_locksport_v2.gguf:1.25@gemma4:26b-a4b")
fi

echo "[entrypoint] Starting llama-server-rs v10 on 0.0.0.0:${PORT}"
echo "[entrypoint] MODELS_DIR=${MODELS_DIR} ($(ls -1 "${MODELS_DIR}"/*.gguf 2>/dev/null | wc -l) gguf)"
echo "[entrypoint] USPACE_CACHE_DIR=${USPACE_CACHE_DIR} TRACE_DIR=${TRACE_DIR}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
fi

exec /app/bin/llama-server-rs \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --models-dir "${MODELS_DIR}" \
  --models-preset /app/local_llm_adk/configs/llama_models_preset.ini \
  --uspace on \
  --uspace-cache-dir "${USPACE_CACHE_DIR}" \
  --trace on \
  --trace-dir "${TRACE_DIR}" \
  --trace-persist on \
  --trace-experts on \
  --activations on \
  --lora-admin "${LLAMA_LORA_ADMIN:-on}" \
  --no-mmap \
  -ngl 99 \
  -c "${LLAMA_CTX_SIZE:-8192}" \
  -np "${LLAMA_N_PARALLEL:-2}" \
  --models-max 1 \
  --mem-budget-mib "${LLAMA_MEM_BUDGET_MIB:-24576}" \
  "${EXTRA_ARGS[@]}"
