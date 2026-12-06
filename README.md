# kube-vllm-lint

**Will this vLLM deployment start, and fit, before you apply it?**

`kube-vllm-lint` reads your Kubernetes YAML and checks every vLLM container against the GPU it will land on:

- **Does the model fit?** Weights per GPU, KV cache left after them, and whether one request at `--max-model-len` fits. That last one is the most common "pod crash-loops on startup" cause.
- **Do the parallel sizes match the GPUs?** `--tensor-parallel-size` vs `nvidia.com/gpu`, attention heads divisible by TP, `/dev/shm` for multi-GPU.
- **Will the pod survive its own probes?** A liveness probe without a startup probe kills the pod while it is still loading weights.
- **Will it download every time?** Gated models without `HF_TOKEN`, and no persistent Hugging Face cache.

It runs offline, reads only files, and changes nothing. Use it locally, in CI, or on `helm template` output.

```console
$ kube-vllm-lint check examples/llama-8b-on-l4.yaml
Deployment/llm/llama-8b  container vllm  (examples/llama-8b-on-l4.yaml:2)
  model meta-llama/Llama-3.1-8B-Instruct | GPU L4 x1 (nodeSelector nvidia.com/gpu.product=NVIDIA-L4) | TP 1
  memory per GPU: 22.5 GiB total, vLLM budget 20.2, weights 15.0, overhead ~1.5, KV cache 3.8 GiB
  KV cache: 128 KiB/token, ~31,024 tokens; max_model_len 131072 = 0.2 full-length requests at once
  ERROR   VL002  KV cache too small: max_model_len (not set, so the model's 131072) needs 16.0 GiB of KV cache
                 for one full-length request, but only ~3.8 GiB is left after weights (3.8 GiB holds ~31024 tokens).
                 vLLM refuses to start.
                 fix: Any one of: --max-model-len 30720 (or `auto`, which fits it to memory); --kv-cache-dtype fp8
                      (halves KV memory); --tensor-parallel-size 2.
  ERROR   VL070  meta-llama/Llama-3.1-8B-Instruct is gated on Hugging Face and the container has no HF_TOKEN, ...
  WARNING VL060  livenessProbe with no startupProbe restarts the container after 90 s. ...
  ...
1 vLLM container(s): 2 error(s), 3 warning(s), 1 info
```

Each finding links to its source: the vLLM code that raises the error (pinned to a commit), or the Kubernetes, NVIDIA or Hugging Face doc.

## Install

```sh
go install github.com/saroan-labs/kube-vllm-lint/cmd/kube-vllm-lint@latest
```

Or download a binary from [Releases](https://github.com/saroan-labs/kube-vllm-lint/releases).

**As a kubectl plugin:** link it once, then use `kubectl vllm-lint check ...`:

```sh
ln -s "$(command -v kube-vllm-lint)" "$(dirname "$(command -v kube-vllm-lint)")/kubectl-vllm_lint"
```

## Use

```sh
# Files or directories (recursive *.yaml, *.yml, *.json)
kube-vllm-lint check deploy/

# Helm or kustomize output
helm template llm ./charts/llm | kube-vllm-lint check -
kustomize build overlays/prod | kube-vllm-lint check -

# GPU not in the manifest? Say which.
kube-vllm-lint check deploy.yaml --gpu A100-80GB

# CI: markdown for a PR comment, exit 2 on errors (or warnings with --strict)
kube-vllm-lint check deploy/ -o markdown --strict
```

**Sizing without a manifest** (`size`): how a model fits at each tensor parallel size.

```console
$ kube-vllm-lint size meta-llama/Llama-3.1-8B-Instruct --gpu L4
meta-llama/Llama-3.1-8B-Instruct on L4 (22.5 GiB, utilization 0.90), max_model_len 131072

TP  GPUs  weights/GPU  KV cache/GPU  KV tokens  longest context  requests at max_model_len  verdict
1   1     15.0 GiB     3.8 GiB       31024      31024            0.2                        KV too small for max_model_len
2   2     7.5 GiB      10.8 GiB      176389     131072           1.3                        fits
4   4     3.7 GiB      14.5 GiB      475311     131072           3.6                        fits
8   8     1.9 GiB      16.4 GiB      1073154    131072           8.2                        fits
```

`kube-vllm-lint models` and `kube-vllm-lint gpus` list what is built in.

### How it finds things

- **vLLM containers:** `vllm serve <model> ...`, `python -m vllm.entrypoints.openai.api_server ...`, `sh -c "... && exec vllm serve ..."`, or a `vllm/vllm-openai` image with args only. `$(VAR)` and `$VAR` are resolved from the container's literal `env` values.
- **The GPU:** from `nodeSelector` or required node affinity on `nvidia.com/gpu.product` (GPU Feature Discovery), `cloud.google.com/gke-accelerator`, `karpenter.k8s.aws/instance-gpu-name`, or an AWS/GCP instance type (`g6.xlarge` is L4, `p4de` is A100-80GB). MIG resources (`nvidia.com/mig-3g.40gb`) are sized as the slice. If the pod could land on several GPU types, it checks against the smallest. Otherwise pass `--gpu`.
- **The model:** a built-in table of 39 popular models (Llama 3.x, Qwen 2.5/3, Mistral, Mixtral, Gemma 2/3, Phi, DeepSeek R1 distills, gpt-oss, plus AWQ and FP8 variants), generated from each model's `config.json` and safetensors sizes on the Hugging Face Hub. Local paths like `/models/Qwen2.5-7B-Instruct` match on the last path element. For other models, pass `--model-config config.json --model-params 8.03B`.

Supported kinds: Pod, Deployment, StatefulSet, DaemonSet, ReplicaSet, Job, CronJob, and `List`.

## Rules

| Rule | Severity | Check |
|---|---|---|
| VL001 | error | Weights plus overhead don't fit in `--gpu-memory-utilization` x GPU memory at this TP |
| VL002 | error / warning / info | KV cache can't hold one request at `max_model_len` (warning when borderline or the model has sliding-window layers; info with `--max-model-len auto`) |
| VL003 | warning | Fewer than 2 full-length requests fit in the KV cache at once |
| VL010 | error / warning | TP x PP x DP is more than the GPUs requested (error) or fewer (warning: idle GPUs) |
| VL011 | error | Attention heads not divisible by `--tensor-parallel-size` |
| VL012 | warning | TP/PP across MIG slices: needs NCCL 2.31+ (experimental) and CUDA driver 13.0+ |
| VL013 | error | vLLM container requests no GPU |
| VL020 | error / warning | `--gpu-memory-utilization` outside (0, 1], or above 0.95 |
| VL030 | error | TP or PP > 1 without a memory-backed `emptyDir` at `/dev/shm` |
| VL040 | error | `--max-model-len` longer than the model's `max_position_embeddings` |
| VL050 | error / warning | bfloat16 on a GPU older than Ampere (error if explicit; warning for `auto`, which recent vLLM downcasts) |
| VL051 | error / info | FP8 or MXFP4 weights on a GPU that can't run them, or FP8 running weight-only |
| VL060 | warning | Liveness without startup probe, or a startup probe, that allows less than 5 minutes for loading |
| VL061 | warning | No readiness probe |
| VL070 | error | Gated model without `HF_TOKEN` |
| VL071 | info | Hugging Face cache not on a persistent volume: weights download again on every restart |
| VL080 | warning | Image tag `latest`, `nightly` or none |
| VL081 | info | `--trust-remote-code` |
| VL090 | info | `--config` file not read |
| VL091 | info / warning | Model not in the table (memory checks skipped), or no model given |
| VL092 | info | GPU type unknown (memory checks skipped) |
| VL093 | info | Flag value uses an env var that can't be resolved |
| VL094 | info | GPUs come from a DRA resource claim (GPU count not checked) |

## How accurate is the memory estimate?

It follows vLLM's own startup accounting: vLLM reserves `gpu_memory_utilization` x total GPU memory, subtracts the weights and the peak activation memory it measures, and gives the rest to the KV cache. If that cache can't hold one sequence of `max_model_len` tokens, vLLM refuses to start ([source](https://github.com/vllm-project/vllm/blob/b338d2085f78c39e0085b80daf79ba70f7021fc0/vllm/v1/core/kv_cache_planning.py#L99-L138)).

- **Weights** are exact for the built-in models: the parameter count (16-bit) or the safetensors file sizes (pre-quantized repos).
- **KV cache per token** is exact for standard attention: 2 x layers x KV heads x head dim x bytes, split across TP ranks and PP stages.
- **Overhead** (activations, CUDA graphs, non-torch memory) is the estimate: 1.5 GiB per GPU, 2.0 GiB with TP > 1. vLLM measures the real value at startup. Override it with `--overhead-gib`. Results within ±10% of the limit are reported as borderline warnings, not errors.
- **Sliding-window models** (Gemma 2/3, gpt-oss, Phi-3) need less KV cache than full attention, so for them a "doesn't fit" is a warning. **MLA models** (DeepSeek V2/V3) aren't sized.

## Status

**v0.1, first release.** The rules are checked against vLLM's source and docs, and the arithmetic against published model configs and the KV-cache limits people report on L4s. It has **not yet been run against live vLLM startups across GPUs**: that comparison (estimate vs. vLLM's logged KV cache size) is the next step. If the estimate is off on your setup, please [open an issue](https://github.com/saroan-labs/kube-vllm-lint/issues) with the vLLM startup log lines that report memory.

Not covered yet: KServe and LeaderWorkerSet (multi-node) resources, AMD GPUs, LoRA adapters, speculative decoding, and vLLM's `--config` YAML. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Related

- [kube-llm-coldstart](https://github.com/saroan-labs/kube-llm-coldstart): once it runs, why did the pod take minutes to become ready?
- [kube-gpu-preflight](https://github.com/saroan-labs/kube-gpu-preflight): will your GPU workloads still run after a driver or CUDA upgrade?

Apache-2.0. Built by [Saroan Labs](https://github.com/saroan-labs).
