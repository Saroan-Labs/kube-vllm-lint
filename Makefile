BIN := bin/kube-vllm-lint
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
COMMIT ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo none)

.PHONY: build test check demo models clean

build:
	go build -ldflags "-s -w -X main.version=$(VERSION) -X main.commit=$(COMMIT)" -o $(BIN) ./cmd/kube-vllm-lint

test:
	go test -race ./...

check:
	@test -z "$$(gofmt -l .)" || (echo "gofmt needed:"; gofmt -l .; exit 1)
	go vet ./...
	go test -race ./...

demo: build
	-$(BIN) check examples/llama-8b-on-l4.yaml
	$(BIN) size meta-llama/Llama-3.1-8B-Instruct --gpu L4

# Regenerate the model table from the Hugging Face Hub (public metadata).
models:
	go run ./cmd/gen-models

clean:
	rm -rf bin dist
