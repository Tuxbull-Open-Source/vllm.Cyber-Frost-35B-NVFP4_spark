# Changelog

All notable changes to this repository are documented here.

## 2026-12-10 — Initial release

- Add vLLM serving profile for `Blackfrost-AI/Cyber-Frost-35B-NVFP4` on DGX Spark (GB10).
- Baseline (derived from `Qwen/Qwen4-35B-A3B`), NVFP4 W4A4 experts + FP8 PLE, vision + MTP.
- Validated on Spark GB10 / `sm_121` / CUDA 13.0: weights 24.8 GiB, engine ~35.1 GiB,
  KV 642,548 tokens @ 524,288 context, MTP acceptance ~76 % in probe, vision and tool
  calling verified on the LAN client path.
- Scripts: `download_model.sh` (pinned revision + SHA-256), `vllm-serve.sh`,
  `vllm.service`, `test_vllm.sh`.
- Publisher benchmark imagery under `assets/`.

## 2026-12-10 — Docs correction

- Clarified image/architecture note: `vllm/vllm-openai:qwen4` is a multi-arch manifest
  (`linux/arm64` + `linux/amd64`); DGX Spark pulls arm64 automatically. Pin the digest or
  a locally re-tagged copy via `IMAGE=`. (Earlier "x86-first / build arm64" wording was imprecise.)

## 2026-12-10 — Make fresh-host setup turnkey

- `download_model.sh`: auto-bootstrap `huggingface_hub` in a local `.venv` when absent; fix
  the `*.md` ignore that dropped `README-tokenizer.md` (listed in `SHA256SUMS`, so verification
  failed); skip `dflash2/*` (~754 MB, unused for the vLLM MTP path).
- Add `preflight.sh` (arch, driver, Docker, NVIDIA Container Toolkit, GPU passthrough, disk).
- README: add Prerequisites section and preflight step.
