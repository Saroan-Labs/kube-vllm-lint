// Package gpus knows the memory and compute capability of common NVIDIA
// GPUs, and how to work out which GPU a pod will land on from the node
// labels it selects.
package gpus

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// GPU is one GPU model. MemMiB is the total memory nvidia-smi reports, which
// is what vLLM multiplies by --gpu-memory-utilization.
type GPU struct {
	Name   string  `json:"name"`
	MemMiB int     `json:"mem_mib"`
	CC     float64 `json:"compute_capability"`
	// MIG is set when the device is a MIG slice, e.g. "1g.10gb".
	MIG string `json:"mig,omitempty"`
}

// MemGiB returns the memory in GiB.
func (g GPU) MemGiB() float64 { return float64(g.MemMiB) / 1024 }

// BF16 reports native bfloat16 support (Ampere and newer).
func (g GPU) BF16() bool { return g.CC >= 8.0 }

// FP8Compute reports native FP8 tensor cores (Ada, Hopper and newer).
func (g GPU) FP8Compute() bool { return g.CC >= 8.9 }

// Table lists the GPUs we know. Memory is the nvidia-smi total; compute
// capability from https://developer.nvidia.com/cuda-gpus.
var Table = []GPU{
	{Name: "T4", MemMiB: 15360, CC: 7.5},
	{Name: "V100-16GB", MemMiB: 16384, CC: 7.0},
	{Name: "V100-32GB", MemMiB: 32768, CC: 7.0},
	{Name: "A10", MemMiB: 23028, CC: 8.6},
	{Name: "A10G", MemMiB: 23028, CC: 8.6},
	{Name: "RTX-3090", MemMiB: 24576, CC: 8.6},
	{Name: "L4", MemMiB: 23034, CC: 8.9},
	{Name: "RTX-4090", MemMiB: 24564, CC: 8.9},
	{Name: "L40", MemMiB: 46068, CC: 8.9},
	{Name: "L40S", MemMiB: 46068, CC: 8.9},
	{Name: "RTX-6000-Ada", MemMiB: 49140, CC: 8.9},
	{Name: "A100-40GB", MemMiB: 40960, CC: 8.0},
	{Name: "A100-80GB", MemMiB: 81920, CC: 8.0},
	{Name: "H100-80GB", MemMiB: 81559, CC: 9.0},
	{Name: "H100-NVL", MemMiB: 95830, CC: 9.0},
	{Name: "H200", MemMiB: 143771, CC: 9.0},
	{Name: "B200", MemMiB: 183359, CC: 10.0},
}

// Find resolves a user-supplied or label-derived GPU name.
func Find(name string) (GPU, bool) {
	n := strings.ToLower(strings.TrimSpace(name))
	if n == "" {
		return GPU{}, false
	}
	for _, g := range Table {
		if strings.ToLower(g.Name) == n {
			return g, true
		}
	}
	if canon := match(n); canon != "" {
		for _, g := range Table {
			if g.Name == canon {
				return g, true
			}
		}
	}
	return GPU{}, false
}

// match maps a lowercased product string (GFD label, GKE accelerator,
// Karpenter GPU name, free text) to a canonical name. Order matters:
// "a100" before "a10", "l40s" before "l40" before "l4".
func match(n string) string {
	has := strings.Contains
	switch {
	case has(n, "b200"):
		return "B200"
	case has(n, "h200"):
		return "H200"
	case has(n, "h100") && has(n, "nvl"):
		return "H100-NVL"
	case has(n, "h100"):
		return "H100-80GB"
	case has(n, "a100") && has(n, "80"):
		return "A100-80GB"
	case has(n, "a100"):
		// A100 without a size: assume the smaller card (worst case).
		return "A100-40GB"
	case has(n, "l40s"):
		return "L40S"
	case has(n, "l40"):
		return "L40"
	case has(n, "6000") && has(n, "ada"):
		return "RTX-6000-Ada"
	case has(n, "4090"):
		return "RTX-4090"
	case has(n, "3090"):
		return "RTX-3090"
	case has(n, "a10g"):
		return "A10G"
	case has(n, "a10"):
		return "A10"
	case has(n, "v100") && has(n, "32"):
		return "V100-32GB"
	case has(n, "v100"):
		return "V100-16GB"
	case has(n, "t4"):
		return "T4"
	case has(n, "l4"):
		return "L4"
	}
	return ""
}

// Label keys that name the GPU product on a node, most specific first.
var productLabels = []string{
	"nvidia.com/gpu.product",              // NVIDIA GPU Feature Discovery
	"cloud.google.com/gke-accelerator",    // GKE
	"karpenter.k8s.aws/instance-gpu-name", // Karpenter on AWS
}

// Instance type prefixes with a single GPU model.
var instancePrefixes = map[string]string{
	// AWS
	"g4dn": "T4", "g5": "A10G", "g6": "L4", "g6e": "L40S", "gr6": "L4",
	"p3": "V100-16GB", "p3dn": "V100-32GB", "p4d": "A100-40GB", "p4de": "A100-80GB",
	"p5": "H100-80GB", "p5e": "H200", "p5en": "H200",
	// GCP
	"g2": "L4", "a2-highgpu": "A100-40GB", "a2-megagpu": "A100-40GB", "a2-ultragpu": "A100-80GB",
	"a3-highgpu": "H100-80GB", "a3-megagpu": "H100-80GB", "a3-edgegpu": "H100-80GB", "a3-ultragpu": "H200",
}

func fromInstanceType(t string) string {
	t = strings.ToLower(t)
	// AWS: g6.xlarge -> g6. GCP: a2-highgpu-1g -> a2-highgpu, g2-standard-8 -> g2.
	if i := strings.IndexByte(t, '.'); i > 0 {
		return instancePrefixes[t[:i]]
	}
	parts := strings.Split(t, "-")
	if len(parts) >= 2 {
		if g := instancePrefixes[parts[0]+"-"+parts[1]]; g != "" {
			return g
		}
	}
	return instancePrefixes[parts[0]]
}

// Candidate is a GPU a pod may land on, with the label that says so.
type Candidate struct {
	GPU GPU
	Via string // e.g. "nodeSelector nvidia.com/gpu.product=NVIDIA-L4"
}

// FromSelectors returns the GPUs a pod can land on, given the label values
// it requires (from nodeSelector and required node affinity). Each key maps
// to the values it allows. The result is sorted smallest memory first.
func FromSelectors(sel map[string][]string, where map[string]string) []Candidate {
	seen := map[string]bool{}
	var out []Candidate
	add := func(canon, key, val string) {
		if canon == "" || seen[canon] {
			return
		}
		g, ok := Find(canon)
		if !ok {
			return
		}
		seen[canon] = true
		out = append(out, Candidate{GPU: g, Via: fmt.Sprintf("%s %s=%s", where[key], key, val)})
	}
	for _, k := range productLabels {
		for _, v := range sel[k] {
			add(match(strings.ToLower(v)), k, v)
		}
	}
	if len(out) == 0 {
		for _, k := range []string{"node.kubernetes.io/instance-type", "beta.kubernetes.io/instance-type"} {
			for _, v := range sel[k] {
				add(fromInstanceType(v), k, v)
			}
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].GPU.MemMiB < out[j].GPU.MemMiB })
	return out
}

// MIG returns the slice a MIG resource name gives, e.g.
// "nvidia.com/mig-1g.10gb" -> MIG "1g.10gb" with ~10 GB. The parent GPU
// (A100 or H100, which share profile names) is unknown from the name, so
// compute capability is the lower of the two (8.0).
func MIG(resource string) (GPU, bool) {
	const p = "nvidia.com/mig-"
	if !strings.HasPrefix(resource, p) {
		return GPU{}, false
	}
	prof := strings.TrimPrefix(resource, p) // "1g.10gb", "3g.40gb"
	i := strings.Index(prof, ".")
	if i < 0 || !strings.HasSuffix(prof, "gb") {
		return GPU{}, false
	}
	gb, err := strconv.ParseFloat(strings.TrimSuffix(prof[i+1:], "gb"), 64)
	if err != nil || gb <= 0 {
		return GPU{}, false
	}
	// nvidia-smi shows slightly less than the profile name (1g.10gb is
	// 9728 MiB), so use 95% of the nominal size.
	return GPU{Name: "MIG " + prof, MemMiB: int(gb * 1024 * 0.95), CC: 8.0, MIG: prof}, true
}

// Names returns the canonical GPU names.
func Names() []string {
	out := make([]string, 0, len(Table))
	for _, g := range Table {
		out = append(out, g.Name)
	}
	return out
}
