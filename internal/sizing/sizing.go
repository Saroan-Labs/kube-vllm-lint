// Package sizing estimates how a model fits on a GPU under vLLM: weights per
// GPU, memory left for the KV cache, and how many tokens that cache holds.
//
// The arithmetic follows vLLM's own startup accounting: it reserves
// gpu_memory_utilization x total GPU memory, subtracts weights and the peak
// activation / non-torch memory it profiles, and gives the rest to the KV
// cache. The cache must hold at least one sequence of max_model_len tokens
// or vLLM refuses to start.
package sizing

import (
	"fmt"
	"math"
	"strings"

	"github.com/saroan-labs/kube-vllm-lint/internal/gpus"
	"github.com/saroan-labs/kube-vllm-lint/internal/models"
)

const GiB = 1 << 30

// Input is everything that changes the answer.
type Input struct {
	Model models.Model
	GPU   gpus.GPU

	TP, PP int

	GPUMemUtil  float64 // default 0.9
	MaxModelLen int     // 0 = model default (max_position_embeddings)

	Dtype        string // auto, bfloat16, half, float16, float32
	Quantization string // --quantization; "" if not set
	KVCacheDtype string // auto, fp8, fp8_e4m3, fp8_e5m2

	CPUOffloadGiB      float64 // --cpu-offload-gb (per GPU)
	KVCacheMemoryBytes int64   // --kv-cache-memory-bytes; 0 = not set

	// OverheadGiB is peak activation + non-torch memory per GPU. 0 = default.
	OverheadGiB float64
}

// Result is the estimate. All memory figures are per GPU, in GiB.
type Result struct {
	TotalGiB    float64 `json:"gpu_total_gib"`
	BudgetGiB   float64 `json:"vllm_budget_gib"`
	WeightsGiB  float64 `json:"weights_gib"`
	OverheadGiB float64 `json:"overhead_gib"`
	KVGiB       float64 `json:"kv_cache_gib"`

	KVBytesPerToken int64 `json:"kv_bytes_per_token"`
	KVTokens        int64 `json:"kv_tokens"`

	MaxModelLen    int     `json:"max_model_len"`
	MaxLenThatFits int     `json:"max_len_that_fits"`
	Concurrency    float64 `json:"full_length_requests"` // KVTokens / MaxModelLen

	// MinUtil is the --gpu-memory-utilization needed for MaxModelLen.
	MinUtil float64 `json:"min_gpu_memory_utilization"`

	WeightsFit bool `json:"weights_fit"`
	KVFits     bool `json:"kv_fits"`
	// UpperBound is set when the KV estimate overstates the need
	// (sliding-window layers), so a "does not fit" is not certain.
	UpperBound bool `json:"kv_estimate_is_upper_bound,omitempty"`
	// NoKV is set when the KV shape is not modelled (MLA).
	NoKV bool `json:"kv_not_estimated,omitempty"`

	Notes []string `json:"notes,omitempty"`
}

// DefaultOverheadGiB is the per-GPU allowance for activations, CUDA graphs
// and non-torch allocations. vLLM measures this at startup; typical logs
// for 7-8B models show 1-2 GiB. Tensor parallelism adds NCCL and custom
// all-reduce buffers.
func DefaultOverheadGiB(tp int) float64 {
	if tp > 1 {
		return 2.0
	}
	return 1.5
}

// Estimate runs the numbers.
func Estimate(in Input) Result {
	tp, pp := max(in.TP, 1), max(in.PP, 1)
	util := in.GPUMemUtil
	if util == 0 {
		util = 0.9
	}
	r := Result{TotalGiB: in.GPU.MemGiB()}
	r.BudgetGiB = util * r.TotalGiB

	r.OverheadGiB = in.OverheadGiB
	if r.OverheadGiB == 0 {
		r.OverheadGiB = DefaultOverheadGiB(tp)
	}

	wBytes, note := weightBytes(in)
	if note != "" {
		r.Notes = append(r.Notes, note)
	}
	r.WeightsGiB = wBytes/float64(tp*pp)/GiB - in.CPUOffloadGiB
	if r.WeightsGiB < 0 {
		r.WeightsGiB = 0
	}

	m := in.Model
	r.MaxModelLen = in.MaxModelLen
	if r.MaxModelLen <= 0 {
		r.MaxModelLen = m.MaxPositionEmbeddings
	}

	if in.KVCacheMemoryBytes > 0 {
		r.KVGiB = float64(in.KVCacheMemoryBytes) / GiB
		r.WeightsFit = r.WeightsGiB+r.OverheadGiB+r.KVGiB <= r.TotalGiB
	} else {
		r.KVGiB = r.BudgetGiB - r.WeightsGiB - r.OverheadGiB
		r.WeightsFit = r.KVGiB > 0
	}

	if m.MLA {
		r.NoKV = true
		r.Notes = append(r.Notes, "multi-head latent attention (MLA): KV cache size not estimated")
		return r
	}
	r.KVBytesPerToken = kvBytesPerToken(m, tp, pp, in.Dtype, in.KVCacheDtype)
	if m.SlidingWindow > 0 {
		r.UpperBound = true
		r.Notes = append(r.Notes, fmt.Sprintf("sliding-window layers (window %d): vLLM needs less KV cache than this full-attention estimate", m.SlidingWindow))
	}
	if r.KVGiB > 0 && r.KVBytesPerToken > 0 {
		r.KVTokens = int64(r.KVGiB * GiB / float64(r.KVBytesPerToken))
	}
	r.MaxLenThatFits = int(r.KVTokens)
	if m.MaxPositionEmbeddings > 0 && r.MaxLenThatFits > m.MaxPositionEmbeddings {
		r.MaxLenThatFits = m.MaxPositionEmbeddings
	}
	if r.MaxModelLen > 0 {
		r.Concurrency = float64(r.KVTokens) / float64(r.MaxModelLen)
		need := float64(r.MaxModelLen) * float64(r.KVBytesPerToken) / GiB
		r.MinUtil = (r.WeightsGiB + r.OverheadGiB + need) / r.TotalGiB
	}
	r.KVFits = r.WeightsFit && r.KVTokens >= int64(r.MaxModelLen)
	return r
}

// weightBytes returns the bytes of weights across all GPUs.
func weightBytes(in Input) (float64, string) {
	m := in.Model
	q := strings.ToLower(in.Quantization)
	switch {
	case m.Quantized():
		// Pre-quantized repo: the files are what gets loaded.
		return float64(m.WeightsBytes), ""
	case strings.Contains(q, "fp8"):
		// Online FP8: linear layers to 1 byte; embeddings and lm_head stay 16-bit.
		emb := 2 * float64(m.Vocab) * float64(m.Hidden)
		return float64(m.Params) + emb, "weights estimated for online FP8 quantization"
	case q == "bitsandbytes":
		return float64(m.Params) * 0.6, "weights estimated for 4-bit bitsandbytes (approximate)"
	case q != "":
		return float64(m.Params) * 2, fmt.Sprintf("--quantization %s on an unquantized repo: weights estimated at 16-bit", in.Quantization)
	case in.Dtype == "float32":
		return float64(m.Params) * 4, ""
	}
	return float64(m.Params) * 2, ""
}

func kvBytesPerToken(m models.Model, tp, pp int, dtype, kvDtype string) int64 {
	elem := int64(2)
	if strings.HasPrefix(strings.ToLower(kvDtype), "fp8") {
		elem = 1
	} else if dtype == "float32" {
		elem = 4
	}
	// KV heads are split across TP ranks; with fewer KV heads than ranks
	// vLLM replicates them so each rank holds one.
	heads := int64(m.KVHeads / tp)
	if heads < 1 {
		heads = 1
	}
	layers := int64(math.Ceil(float64(m.Layers) / float64(pp)))
	return 2 * layers * heads * int64(m.HeadDim) * elem
}

// RoundDown rounds a token count down to a friendly multiple for advice.
func RoundDown(n int) int {
	switch {
	case n >= 8192:
		return n / 1024 * 1024
	case n >= 1024:
		return n / 256 * 256
	}
	return n
}
