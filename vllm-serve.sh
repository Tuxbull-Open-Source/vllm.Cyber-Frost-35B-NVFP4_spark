#!/usr/bin/env bash
# vllm-serve.sh — Serve Blackfrost-AI/Cyber-Frost-35B-NVFP4 with vLLM (Docker).
# Target: DGX Spark GB10 (sm_121, CUDA 13). All settings overridable via env.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# --- Model / image -------------------------------------------------------
MODEL_HOST="${MODEL_HOST:-${SCRIPT_DIR}/models/Cyber-Frost-35B-NVFP4}"
SERVED_NAME="${SERVED_NAME:-Cyber-Frost-35B-NVFP4}"
# Reference image from the model card. On ARM64/GB10 you must use an ARM64 build
# of the same vLLM commit (0.1.dev26393+gf247de72b); point IMAGE at it.
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4}"
CONTAINER_NAME="${CONTAINER_NAME:-cyberfrost-vllm}"

# --- Network -------------------------------------------------------------
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

# --- Serving knobs -------------------------------------------------------
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
KV_CACHE_BYTES="${KV_CACHE_BYTES:-8000000000}"
MEM_MAX="${MEM_MAX:-}"           # e.g. 82000000000 to hard-cap the container
GPU_DEVICES="${GPU_DEVICES:-0}"

[ -d "${MODEL_HOST}" ] || { echo "Model not found: ${MODEL_HOST}"; echo "Run: bash ${SCRIPT_DIR}/download_model.sh"; exit 1; }

DOCKER_ARGS=(
  run --rm --name "${CONTAINER_NAME}"
  --gpus "device=${GPU_DEVICES}"
  --cap-drop=ALL --security-opt=no-new-privileges
  --shm-size=2g --pids-limit=2048
  -p "${HOST}:${PORT}:8000"
  --mount "type=bind,src=${MODEL_HOST},dst=/model,readonly"
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -e VLLM_NO_USAGE_STATS=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800
)
[ -n "${MEM_MAX}" ] && DOCKER_ARGS+=( --memory "${MEM_MAX}" --memory-swap "${MEM_MAX}" )

echo "=== GPU ==="; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "=== Serving ${SERVED_NAME} on ${HOST}:${PORT} (ctx=${MAX_MODEL_LEN}, kv=${KV_CACHE_BYTES}B, image=${IMAGE}) ==="

exec docker "${DOCKER_ARGS[@]}" "${IMAGE}" \
  /model \
  --served-model-name "${SERVED_NAME}" \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --kv-cache-memory-bytes "${KV_CACHE_BYTES}" \
  --enforce-eager \
  --disable-flashinfer-autotune \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --load-format safetensors \
  --safetensors-load-strategy lazy \
  --engram-config '{"disk_offload":true}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}' \
  --host 0.0.0.0 --port 8000
