#!/usr/bin/env bash
# preflight.sh — read-only readiness checks for a fresh DGX Spark before starting.
# Verifies arch, Docker, NVIDIA Container Toolkit, GPU passthrough, disk headroom.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${SCRIPT_DIR}/models"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4}"
fail=0
ok()   { printf 'ok    : %s\n' "$*"; }
warn() { printf 'WARN  : %s\n' "$*"; }
err()  { printf 'FAIL  : %s\n' "$*"; fail=1; }

echo "=== Preflight: Cyber-Frost-35B-NVFP4 on DGX Spark ==="
arch="$(uname -m)"
[ "$arch" = "aarch64" ] && ok "arch $arch" || warn "arch $arch (arm64 image expected on GB10; amd64 host needs a matching image)"

command -v docker >/dev/null 2>&1 && ok "docker present" || err "docker not found"
command -v nvidia-ctk >/dev/null 2>&1 && ok "nvidia-container-toolkit present" || err "nvidia-container-toolkit missing (needed for --gpus)"

if command -v nvidia-smi >/dev/null 2>&1; then
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
  if [ -n "$drv" ]; then ok "driver $drv (CUDA 13 image needs a recent 5xx driver)"; else err "nvidia-smi did not report a driver"; fi
  nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sed 's/^/gpu    : /'
else
  err "nvidia-smi not found (NVIDIA driver missing?)"
fi

# GPU passthrough smoke test — only if the image is already present (avoid a surprise pull).
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
  if docker run --rm --gpus device=0 --entrypoint nvidia-smi "$IMAGE" -L >/dev/null 2>&1; then
    ok "GPU passthrough works (--gpus device=0)"
  else
    err "GPU passthrough failed for $IMAGE"
  fi
else
  warn "image $IMAGE not pulled yet; vllm-serve.sh will pull it (or: docker pull $IMAGE)"
fi

# Disk headroom (~47 GB weights + ~15 GB image layers).
mkdir -p "$MODEL_DIR" 2>/dev/null || true
avail="$(df -Pk "$MODEL_DIR" 2>/dev/null | awk 'NR==2{print int($4/1024/1024)}')"
if [ -n "${avail:-}" ]; then
  [ "$avail" -ge 70 ] && ok "free space ${avail} GiB" || warn "free space ${avail} GiB (<70 GiB recommended)"
fi

python3 -c 'import huggingface_hub' >/dev/null 2>&1 && ok "huggingface_hub importable" || warn "huggingface_hub missing (download_model.sh will bootstrap a .venv)"

echo ""
if [ "$fail" = 0 ]; then
  echo "Preflight: PASS (warnings, if any, are advisory)"
else
  echo "Preflight: FAIL — fix the FAIL items above before starting"
fi
exit "$fail"
