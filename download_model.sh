#!/usr/bin/env bash
# download_model.sh — Download Blackfrost-AI/Cyber-Frost-35B-NVFP4 (pinned) and verify.
# Requires: huggingface_hub  (pip install -U huggingface_hub) and sha256sum.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${SCRIPT_DIR}/models"
MODEL_REPO="${MODEL_REPO:-Blackfrost-AI/Cyber-Frost-35B-NVFP4}"
# Pin the immutable revision used/validated here (override deliberately if you know why).
MODEL_REV="${MODEL_REV:-76320649fcbedf1171f1e39b0e21367f014c260e}"
TARGET="${MODEL_DIR}/Cyber-Frost-35B-NVFP4"

mkdir -p "${MODEL_DIR}"
echo "=== Model Download ==="
echo "Repo:   ${MODEL_REPO}"
echo "Rev:    ${MODEL_REV}"
echo "Target: ${TARGET}"
echo "Size:   ~47 GB (11 shards)"
echo ""

if [ -f "${TARGET}/SHA256SUMS" ] && [ -f "${TARGET}/model-00011-of-00011.safetensors" ]; then
  echo "Model already present:"
  du -sh "${TARGET}"
  echo "To re-download, remove and retry:  rm -rf '${TARGET}' && bash $0"
else
  echo "Downloading ${MODEL_REPO} @ ${MODEL_REV} ..."
  python3 - "$MODEL_REPO" "$MODEL_REV" "$TARGET" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
repo, rev, target = sys.argv[1], sys.argv[2], sys.argv[3]
path = snapshot_download(
    repo_id=repo, revision=rev, local_dir=target,
    ignore_patterns=["ASSETS/*", "evidence/*", "DWM_RECIPE/*", "*.md", ".gitattributes"],
)
print("Downloaded to:", path)
PY
fi

echo ""
echo "=== SHA-256 verification ==="
( cd "${TARGET}" && sha256sum -c SHA256SUMS )

echo ""
echo "Download complete. Start the server with:  bash ${SCRIPT_DIR}/vllm-serve.sh"
