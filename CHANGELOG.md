# Changelog

## v0.1.0 (2026-12-06)

First version.

- `check`: lints vLLM containers in Kubernetes YAML (files, directories, stdin) with 23 rules: model and KV-cache fit (VL001-VL003), parallelism vs GPUs requested (VL010-VL013), memory utilization (VL020), `/dev/shm` (VL030), context length (VL040), dtype and quantization vs GPU (VL050-VL051), probes (VL060-VL061), Hugging Face downloads (VL070-VL071), image and trust (VL080-VL081), and what couldn't be checked (VL090-VL094).
- `size`: weights, KV cache, longest context and full-length requests for a model on a GPU at TP 1, 2, 4 and 8.
- Built-in table of 39 models generated from Hugging Face `config.json` and safetensors metadata (`make models`), and 17 NVIDIA GPUs.
- GPU detected from GPU Feature Discovery, GKE and Karpenter labels, AWS/GCP instance types, and MIG resource names.
- Output as table, markdown or JSON; exit code 2 on errors (or warnings with `--strict`).
