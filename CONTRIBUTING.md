# Contributing

Thanks for helping. The most useful thing you can send is a **wrong verdict from a real deployment**.

## The estimate is wrong on my setup

Open an issue with:

1. The vLLM version (image tag), GPU, and the model.
2. The output of `kube-vllm-lint check <file> -o markdown`.
3. The vLLM startup log lines about memory: the ones reporting model weights, peak activation memory, available KV cache memory, and "GPU KV cache size" / "Maximum concurrency". **Remove secrets first** (Hugging Face tokens, internal URLs).

That lets us compare the estimate with what vLLM measured.

## Adding a model

1. Append it to [`internal/models/data/sources.yaml`](internal/models/data/sources.yaml). For a gated repo, add `config:` pointing at an ungated mirror with an identical `config.json`.
2. Run `make models`. It reads public Hub metadata only; no token is used.
3. Commit both `sources.yaml` and the regenerated `models.yaml`.

## Adding or changing a rule

- Rules live in [`internal/lint/lint.go`](internal/lint/lint.go). Each finding cites a source: link the vLLM code that raises the error, **pinned to a commit**, or the official doc. Say which vLLM versions the behaviour applies to if it changed recently.
- Add a case to `TestRules` in `internal/lint/lint_test.go` and a row to the README rules table (`TestReadmeListsRules` checks this).
- Prefer warnings over errors unless vLLM or Kubernetes refuses to run.

## Code changes

```sh
make check   # gofmt, go vet, tests with -race
make build   # ./bin/kube-vllm-lint
make demo    # run against examples/
```

- Go, one dependency (YAML). Keep it that way where possible.
- The tool must stay offline and read-only.
- Open an issue before large changes so we can agree on the approach.
