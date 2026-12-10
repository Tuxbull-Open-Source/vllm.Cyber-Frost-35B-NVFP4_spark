#!/usr/bin/env bash
# download_model.sh — Download Blackfrost-AI/Cyber-Frost-35B-NVFP4 (pinned) and verify.
# Bootstraps huggingface_hub into a local .venv if it is not importable in system python3,
# then downloads the checkpoint and runs sha256sum -c against the publisher manifest.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${SCRIPT_DIR}/models"
MODEL_REPO="${MODEL_REPO:-Blackfrost-AI/Cyber-Frost-35B-NVFP4}"
# Pin the immutable revision used/validated here (override deliberately if you know why).
MODEL_REV="${MODEL_REV:-76320649fcbedf1171f1e39b0e21367f014c260e}"
TARGET="${MODEL_DIR}/Cyber-Frost-35B-NVFP4"

# Pick an interpreter that can import huggingface_hub; bootstrap a .venv if none can.
PY=""
if python3 -c 'import huggingface_hub' >/dev/null 2>&1; then
  PY="python3"
else
  echo "huggingface_hub not importable in python3; preparing a local .venv ..."
  [ -x "${SCRIPT_DIR}/.venv/bin/python" ] || python3 -m venv "${SCRIPT_DIR}/.venv"
  "${SCRIPT_DIR}/.venv/bin/pip" install -q -U huggingface_hub
  PY="${SCRIPT_DIR}/.venv/bin/python"
  echo "installed huggingface_hub into ${SCRIPT_DIR}/.venv"
fi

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
  echo "To re-download:  rm -rf '${TARGET}' && bash $0"
else
  echo "Downloading ${MODEL_REPO} @ ${MODEL_REV} ..."
  "${PY}" - "$MODEL_REPO" "$MODEL_REV" "$TARGET" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, target = sys.argv[1], sys.argv[2], sys.argv[3]
path = snapshot_download(
    repo_id=repo,
    revision=rev,
    local_dir=target,
    # Keep EVERY file listed in SHA256SUMS. Do NOT drop *.md: README-tokenizer.md is
    # checksummed and its absence makes `sha256sum -c` fail. Only skip the large,
    # non-model subtrees.
    ignore_patterns=["ASSETS/*", "evidence/*", "DWM_RECIPE/*", "dflash2/*", ".gitattributes"],
)
print("Downloaded to:", path)
PY
fi

echo ""
echo "=== SHA-256 verification ==="
( cd "${TARGET}" && sha256sum -c SHA256SUMS )

echo ""
echo "Download complete. Start the server with:  bash ${SCRIPT_DIR}/vllm-serve.sh"
