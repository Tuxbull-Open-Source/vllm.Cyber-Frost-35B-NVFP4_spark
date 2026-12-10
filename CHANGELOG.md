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
