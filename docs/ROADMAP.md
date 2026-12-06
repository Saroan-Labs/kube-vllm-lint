# Roadmap

## Next

- **Check the estimate against real startups.** Run the examples on L4, A10G and A100 and compare predicted KV cache with vLLM's logged "GPU KV cache size". Publish the comparison in the README.
- **KServe** `ServingRuntime` / `InferenceService` and **LeaderWorkerSet** (multi-node TP x PP across pods).
- **SARIF output** for GitHub code scanning annotations on pull requests.
- A **static sizing page** (model + GPU + context → GPUs needed), built from the same engine.

## Later

- Read vLLM's `--config` YAML.
- LoRA adapters (`--max-loras`, `--max-lora-rank`) and speculative decoding memory.
- `--hf` to fetch `config.json` for models outside the table (opt-in network).
- AMD GPUs (ROCm vLLM images).

## Not planned

- Changing manifests automatically. The tool reports; you decide.
