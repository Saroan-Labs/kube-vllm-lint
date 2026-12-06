package sizing

import (
	"testing"

	"github.com/saroan-labs/kube-vllm-lint/internal/gpus"
	"github.com/saroan-labs/kube-vllm-lint/internal/models"
)

func model(t *testing.T, id string) models.Model {
	ms, err := models.Builtin()
	if err != nil {
		t.Fatal(err)
	}
	m, ok := models.Lookup(ms, id)
	if !ok {
		t.Fatalf("%s not in table", id)
	}
	return m
}

func gpu(t *testing.T, n string) gpus.GPU {
	g, ok := gpus.Find(n)
	if !ok {
		t.Fatal(n)
	}
	return g
}

func TestKVBytesPerToken(t *testing.T) {
	q := model(t, "Qwen/Qwen2.5-7B-Instruct") // 28 layers, 4 KV heads, head_dim 128
	if got := kvBytesPerToken(q, 1, 1, "auto", "auto"); got != 2*28*4*128*2 {
		t.Errorf("Qwen2.5-7B = %d", got)
	}
	if got := kvBytesPerToken(q, 2, 1, "auto", "fp8"); got != 2*28*2*128*1 {
		t.Errorf("TP2 fp8 = %d", got)
	}
	// 4 KV heads on 8 ranks: replicated, one head each.
	if got := kvBytesPerToken(q, 8, 1, "auto", "auto"); got != 2*28*1*128*2 {
		t.Errorf("TP8 replicated = %d", got)
	}
	// Pipeline parallel splits layers.
	if got := kvBytesPerToken(q, 1, 2, "auto", "auto"); got != 2*14*4*128*2 {
		t.Errorf("PP2 = %d", got)
	}
}

func TestLlama8BOnL4(t *testing.T) {
	m, g := model(t, "meta-llama/Llama-3.1-8B-Instruct"), gpu(t, "L4")
	// Default context (131072) does not fit: the classic startup failure.
	r := Estimate(Input{Model: m, GPU: g, TP: 1})
	if r.KVFits || !r.WeightsFit {
		t.Fatalf("default context should not fit: %+v", r)
	}
	if r.KVTokens < 20000 || r.KVTokens > 40000 {
		t.Errorf("KV tokens %d outside the 20k-40k reported on L4", r.KVTokens)
	}
	r = Estimate(Input{Model: m, GPU: g, TP: 1, MaxModelLen: 8192})
	if !r.KVFits {
		t.Errorf("8k context should fit: %+v", r)
	}
	r = Estimate(Input{Model: m, GPU: g, TP: 1, KVCacheDtype: "fp8"})
	if r.KVTokens < 2*20000 {
		t.Errorf("fp8 KV should double tokens: %d", r.KVTokens)
	}
}

func TestWeights(t *testing.T) {
	g := gpu(t, "A100-80GB")
	m := model(t, "meta-llama/Llama-3.1-70B-Instruct")
	if r := Estimate(Input{Model: m, GPU: g, TP: 1}); r.WeightsFit {
		t.Errorf("70B bf16 fits on one A100-80GB: %+v", r)
	}
	if r := Estimate(Input{Model: m, GPU: g, TP: 4, MaxModelLen: 32768}); !r.KVFits {
		t.Errorf("70B TP4 on A100-80GB should fit 32k: %+v", r)
	}
	awq := model(t, "hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4")
	if r := Estimate(Input{Model: awq, GPU: g, TP: 1, MaxModelLen: 8192}); !r.KVFits {
		t.Errorf("70B AWQ on one A100-80GB at 8k should fit: %+v", r)
	}
	fp8 := Estimate(Input{Model: m, GPU: g, TP: 1, Quantization: "fp8"})
	if fp8.WeightsGiB > 70 || fp8.WeightsGiB < 65 {
		t.Errorf("online fp8 70B weights = %.1f GiB", fp8.WeightsGiB)
	}
}

func TestSlidingWindowUpperBound(t *testing.T) {
	r := Estimate(Input{Model: model(t, "google/gemma-3-27b-it"), GPU: gpu(t, "H100-80GB"), TP: 1})
	if !r.UpperBound {
		t.Error("gemma 3 should be flagged as upper bound")
	}
}

func TestRoundDown(t *testing.T) {
	for in, want := range map[int]int{31024: 30720, 5000: 4864, 900: 900} {
		if got := RoundDown(in); got != want {
			t.Errorf("RoundDown(%d) = %d, want %d", in, got, want)
		}
	}
}
