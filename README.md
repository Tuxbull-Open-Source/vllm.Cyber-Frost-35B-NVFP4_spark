# vLLM DGX Spark — Cyber-Frost-35B-NVFP4 (NVFP4 W4A4, MoE, MTP, Vision)

Optimized vLLM inference setup for **DGX Spark (GB10, Grace Blackwell ARM64)** with
128 GB unified memory. Serves **`Blackfrost-AI/Cyber-Frost-35B-NVFP4`** over an
OpenAI-compatible API on port 8000.

![Blackfrost AI](assets/BLACKFROST-AI-BANNER.png)

## Derived from / Herkunft

This model is a **derivative of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)**
(Apache-2.0) — same architecture (`Qwen4MoeForConditionalGeneration`), MTP and vision
preserved. Blackfrost-AI applied Domain Weight Modification (DWM) plus a BF16 LoRA
("Cyber-Heal") and a quantization pass, producing the `Cyber-Frost-35B` release family
(BF16 / FP8 / NVFP4). This repository documents the **NVFP4** variant.

- **Upstream model (Hugging Face):** https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-NVFP4
- **Base architecture:** https://huggingface.co/Qwen/Qwen4-35B-A3B
- **Pinned revision used here:** `76320649fcbedf1171f1e39b0e21367f014c260e`
- **License:** Apache-2.0 (inherited from Qwen4-35B-A3B)

## Was / Wie / Wozu

- **Was (What):** A ready-to-run vLLM launch profile that serves `Cyber-Frost-35B-NVFP4`
  (NVFP4 W4A4 gs=16 routed experts + FP8 PLE, vision + MTP) on a single DGX Spark GB10.
- **Wozu (Why):** The 35B MoE with ~3B active params fits a single GB10 unified-memory GPU
  in NVFP4, giving near-BF16 capability (see benchmarks) at a much smaller footprint than
  the FP8/BF16 variants. This repo captures the exact flags that were verified to load and
  serve the checkpoint on ARM64/CUDA 13.
- **Wie (How):** A pinned vLLM container image, the model mounted read-only, TP=1,
  512K context with an 8 GB FP8 KV budget, FP8 indexer KV, lazy safetensors load,
  NVMe/CPU offload for the large PLE embedding (`--engram-config`), and native MTP
  speculative decoding. Optional systemd unit and a memory-guard slice make it
  reboot-safe.

## Prerequisites (fresh DGX Spark)

- **OS/arch:** DGX OS (Ubuntu 24.04) on **`aarch64`** (Grace Blackwell GB10, `sm_121`).
- **NVIDIA driver:** a recent 5xx driver (validated on 580.196.07) that supports the CUDA 13 runtime in the image; `nvidia-smi` must report the GPU.
- **Docker + NVIDIA Container Toolkit** (`nvidia-ctk`) so `docker run --gpus …` works. DGX OS ships both; a bare Ubuntu does not.
- **Disk:** ~70 GB free (≈47 GB weights + image layers).
- **Python 3** for the downloader — `download_model.sh` auto-installs `huggingface_hub` into a local `.venv` if it is missing.

Run `bash preflight.sh` to verify all of the above before starting.

## Quickstart

```bash
git clone https://github.com/Tuxbull-Open-Source/vllm.Cyber-Frost-35B-NVFP4_spark.git
cd vllm.Cyber-Frost-35B-NVFP4_spark
bash preflight.sh                # arch, driver, docker, GPU passthrough, disk
bash download_model.sh           # ~47 GB, pinned revision, SHA-256 verified
bash vllm-serve.sh               # start the container on :8000
bash test_vllm.sh                # health + text + vision + tools smoke test
```

Default endpoint: `http://<SPARK_HOST>:8000/v1`, served model id `Cyber-Frost-35B-NVFP4`.

## Performance

Measured on this deployment (DGX Spark GB10, single GPU, TP=1, 512K context, 8 GB KV, MTP):

| Metric | Value |
|--------|-------|
| Model weights (device) | 24.8 GiB |
| Engine GPU allocation (idle, incl. KV) | ~35.1 GiB |
| KV cache | 642,548 tokens (1.23× concurrency @ 524,288) |
| Weight load time | 8.6 s |
| Engine init (profile + KV + warmup) | 41.5 s |
| MTP acceptance (measured probe) | 80 / 105 draft tokens (~76 %) |
| Vision | encoder cache 16,384 image-embedding tokens; red/blue probes correct |
| Tool calling | native `tool_calls`, `finish_reason=tool_calls` |

Publisher reference (B300 `sm_103`, TP=2, 1M context, `vllm/vllm-openai:qwen4`):
**356.98 tok/s**, **0.074 s TTFT**, 13.97 GiB/GPU. Publisher DGX-Spark GB10 evidence:
single-stream ~58–160 tok/s, up to ~336 tok/s aggregate at concurrency 16, cold start ~15 s.

> These are deployment measurements, not a model-quality benchmark. See the
> [Benchmarks](#benchmarks) section for the publisher's capability scores.

## Architecture

- **Model:** Cyber-Frost-35B-NVFP4 — 35B total / ~3B active MoE (256 experts, 8 active/token), hybrid linear/full attention, hyper-connections, PLE (per-layer embedding).
- **Quantization:** ModelOpt **NVFP4 W4A4** for routed experts (`group_size=16`) + **FP8 PLE**; vision, MTP, routers, norms and shared experts kept in BF16.
- **Format:** Safetensors, 11 shards, ~46.9 GB on disk.
- **Inference engine:** vLLM `0.1.dev26393+gf247de72b` (Qwen4 build), torch 2.14.0+cu132, transformers 5.24.1, FlashInfer 0.7.6 (Blackwell `sm_121` cubins).
- **Speculative decoding:** native MTP, 1 draft token.
- **Hardware:** DGX Spark (GB10), 128 GB unified memory, `sm_121`, CUDA 13.0.
- **Why NVFP4:** ~25 GiB device weights vs ~36 GiB for the FP8 sibling — more KV headroom on unified memory, while retaining the same architecture and capabilities.

## Features

- **Reasoning + tools:** `--reasoning-parser qwen4`, `--tool-call-parser qwen4`, `--enable-auto-tool-choice` → separate `reasoning`, clean `content`, native `tool_calls`.
- **Vision:** on by default (`Qwen4MoeForConditionalGeneration`, `image-text-to-text`); encoder cache budget reserved from KV.
- **Long context:** 524,288 tokens configured, FP8 KV cache + FP8 indexer KV, `--max-num-seqs 2`.
- **MTP:** `--speculative-config '{"method":"mtp","num_speculative_tokens":1,...}'` (verify drafts/accepted via `/metrics`).
- **PLE offload:** `--engram-config '{"disk_offload":true}'` keeps the ~19 GiB PLE embedding off the hot path.
- **Lazy load + eager:** `--load-format safetensors --safetensors-load-strategy lazy`, `--enforce-eager` for fast first response.
- **Served id:** `Cyber-Frost-35B-NVFP4` (the exact server id, not the filesystem path).

## Files

| File | Purpose |
|------|---------|
| `download_model.sh` | Download the pinned model via `huggingface_hub` (+ auto-bootstrap) and SHA-256 verify |
| `preflight.sh` | Read-only checks: arch, driver, docker, NVIDIA toolkit, GPU passthrough, disk |
| `vllm-serve.sh` | Start vLLM in Docker with all optimized flags |
| `vllm.service` | Systemd unit (optional memory-guard slice documented inside) |
| `test_vllm.sh` | API smoke test (models, chat, vision, tools) |
| `assets/` | Benchmark / release images from the publisher |

## Systemd Autostart

```bash
sudo cp vllm.service /etc/systemd/system/cyberfrost-vllm.service   # adjust paths first
sudo systemctl daemon-reload
sudo systemctl enable --now cyberfrost-vllm.service
journalctl -u cyberfrost-vllm.service -f
```

See the comments in `vllm.service` for the optional `qwen4native.slice` memory guard
(`MemoryHigh`/`MemoryMax`/`MemorySwapMax=0`) that bounds the container on unified memory.

## Hermes Configuration

```bash
hermes config set providers.spark.base_url http://<SPARK_HOST>:8000/v1
hermes config set providers.spark.default_model Cyber-Frost-35B-NVFP4
hermes config set model.default Cyber-Frost-35B-NVFP4
hermes config set model.provider spark
```

For a picker entry `spark:Cyber-Frost-35B-NVFP4`:

```bash
hermes config set providers.spark.models '[{"id":"Cyber-Frost-35B-NVFP4","label":"spark:Cyber-Frost-35B-NVFP4"}]'
```

Wire model id is always `Cyber-Frost-35B-NVFP4`.

## Benchmarks

Publisher capability evaluation (see the images — "Cyber-Frost-35B vs Stock Qwen4-35B-A3B",
full 922-item STEM/Code/Sec suite + blind compliance evaluation, 0 judge errors):

- **STEM-922 combined:** 90.46 % (834/922) vs stock 89.05 % — zero capability tax.
- **Secure & safety operations:** 96.67 % (SecEval 145/150, Cyber-10 10/10).
- **443-prompt non-refusal:** 75.40 % (105/443 refused) vs stock 20.54 %; 0/75 XSTest false refusals.
- **HumanEval:** 96.95 %; **GPQA-Diamond:** 87.88 %.

![Cyber-Frost-35B vs Stock Qwen4-35B-A3B](assets/Cyber-Frost-35B_vs_Stock_Benchmark_Comparison.png)

![Release family and cyber profile](assets/Cyber-Frost-35B_Release_Family_and_Cyber_Profile.png)

![DGX Spark desktop spotlight](assets/Cyber-Frost-35B_DGX_Spark_Desktop_Spotlight.png)

![Flare / DFlash2 on DGX Spark](assets/Cyber-Frost-35B_Flare_DFlash2_DGX_Spark.png)

> Scores are the publisher's measurements (Blackfrost AI) on published hardware; they are
> not re-run by this repository. This repo covers the **serving configuration** on GB10.

## Known Issues

- **Multi-arch image — pin the digest:** `vllm/vllm-openai:qwen4` is a **multi-arch manifest list** (index `sha256:63a160da…`) containing both `linux/arm64` (`sha256:d835af2c…`) and `linux/amd64` (`sha256:5db74326…`). On DGX Spark (`aarch64`) Docker pulls the arm64 variant automatically — no emulation and **no custom build needed**. Because a tag can move, pin the digest (`IMAGE=vllm/vllm-openai:qwen4@sha256:d835af2c…`) or use a locally re-tagged verified copy (this deployment re-tagged the arm64 variant as `qwen4-verified:arm64`, image ID `sha256:b20a53a6…`). Set `IMAGE=` in `vllm-serve.sh` to select the exact build; verify with `docker buildx imagetools inspect vllm/vllm-openai:qwen4`.
- **Quantization is auto-detected:** `config.json` carries `quantization_config` (NVFP4 experts + FP8 PLE). Do **not** add `--quantization`/`--kv-cache-dtype` overrides that contradict it — keep FP8 for the main and indexer KV.
- **MTP draft is text-only:** the draft model warns it does not receive multimodal embeddings; vision is served by the target model, speculation applies to text.
- **`--tokenizer-mode qwen4`** is optional; the checkpoint ships `tokenization_qwen4.py` and works with the default tokenizer. Add it only if you see tokenizer errors.
- **Unified-memory guard:** the container's GPU allocation is **not** visible to Docker/systemd `MemoryCurrent`. Use `nvidia-smi` for device usage and keep an external memory slice/watchdog if you need a hard ceiling.
- **Reduced-refusal model:** this is a deliberately low-refusal ("derisked") cybersecurity model. Use only within authorized security operations and your own policy controls.

## License & Attribution

- Model and weights: **Apache-2.0**, © the Qwen Team (base `Qwen/Qwen4-35B-A3B`) and Blackfrost AI (derivative).
- This repository (configuration/docs/scripts): Apache-2.0. See [`LICENSE`](LICENSE).
- Documentation is sanitized: the host address is a placeholder (`<SPARK_HOST>`); the real endpoint lives in the operator's private runbook.
