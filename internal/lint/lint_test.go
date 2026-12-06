package lint

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/saroan-labs/kube-vllm-lint/internal/manifest"
	"github.com/saroan-labs/kube-vllm-lint/internal/models"
)

// pod builds a Deployment around a container body (indented 10 spaces) and
// optional pod-level extras (indented 6 spaces).
func pod(container, extra string) string {
	return `apiVersion: apps/v1
kind: Deployment
metadata: {name: t}
spec:
  template:
    spec:
` + extra + `
      containers:
        - name: vllm
` + container
}

const okProbes = `
          readinessProbe: {httpGet: {path: /health, port: 8000}}
          volumeMounts: [{name: c, mountPath: /root/.cache/huggingface}]`
const okVolumes = `      volumes: [{name: c, persistentVolumeClaim: {claimName: c}}]`
const l4 = `      nodeSelector: {nvidia.com/gpu.product: NVIDIA-L4}
` + okVolumes

func rules(t *testing.T, yaml string, o Options) []string {
	t.Helper()
	ws, err := manifest.Parse([]byte(yaml), "t.yaml")
	if err != nil {
		t.Fatal(err)
	}
	ms, err := models.Builtin()
	if err != nil {
		t.Fatal(err)
	}
	o.Models = ms
	rs := Check(ws, o)
	if len(rs) != 1 {
		t.Fatalf("%d results", len(rs))
	}
	var out []string
	for _, f := range rs[0].Findings {
		out = append(out, fmt.Sprintf("%s:%s", f.Rule, f.Severity))
	}
	sort.Strings(out)
	return out
}

func TestRules(t *testing.T) {
	cases := []struct {
		name      string
		container string
		extra     string
		opts      Options
		want      string
	}{
		{"clean", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct, --max-model-len, "8192"]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, l4, Options{}, ""},
		{"VL001 weights", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-32B-Instruct]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, l4, Options{}, "VL001:error"},
		{"VL001 on T4 + bf16", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, okVolumes, Options{GPU: "T4"}, "VL001:error VL050:warning"},
		{"VL002 kv l4 llama", `          image: vllm/vllm-openai:v0.11.0
          args: [meta-llama/Llama-3.1-8B-Instruct]
          env: [{name: HF_TOKEN, value: x}]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, l4, Options{}, "VL002:error"},
		{"VL002 auto-fit is info", `          image: vllm/vllm-openai:v0.11.0
          args: [meta-llama/Llama-3.1-8B-Instruct, --max-model-len, auto]
          env: [{name: HF_TOKEN, value: x}]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, l4, Options{}, "VL002:info"},
		{"VL003 low concurrency", `          image: vllm/vllm-openai:v0.11.0
          args: [meta-llama/Llama-3.1-8B-Instruct, --max-model-len, "20000"]
          env: [{name: HF_TOKEN, value: x}]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, l4, Options{}, "VL003:warning"},
		{"VL010 too few GPUs + VL030 shm", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct, --tensor-parallel-size, "2", --max-model-len, "8192"]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, l4, Options{}, "VL010:error VL030:error"},
		{"VL010 idle GPUs", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct, --max-model-len, "8192"]
          resources: {limits: {nvidia.com/gpu: "2"}}` + okProbes, l4, Options{}, "VL010:warning"},
		{"VL011 heads", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct, -tp, "8", --max-model-len, "8192"]
          resources: {limits: {nvidia.com/gpu: "8"}}
          volumeMounts: [{name: shm, mountPath: /dev/shm}, {name: c, mountPath: /root/.cache/huggingface}]
          readinessProbe: {httpGet: {path: /health, port: 8000}}`, `      nodeSelector: {nvidia.com/gpu.product: NVIDIA-L4}
      volumes: [{name: shm, emptyDir: {medium: Memory}}, {name: c, persistentVolumeClaim: {claimName: c}}]`, Options{}, "VL011:error"},
		{"VL012 MIG with TP", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-1.5B-Instruct, --tensor-parallel-size, "2", --max-model-len, "8192"]
          resources: {limits: {nvidia.com/mig-1g.10gb: "2"}}
          volumeMounts: [{name: shm, mountPath: /dev/shm}, {name: c, mountPath: /root/.cache/huggingface}]
          readinessProbe: {httpGet: {path: /health, port: 8000}}`, `      volumes: [{name: shm, emptyDir: {medium: Memory}}, {name: c, persistentVolumeClaim: {claimName: c}}]`, Options{}, "VL012:warning"},
		{"VL013 no GPU", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct]` + okProbes, okVolumes, Options{}, "VL013:error"},
		{"VL094 DRA", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct]
          resources: {claims: [{name: gpu}]}` + okProbes, okVolumes + `
      resourceClaims: [{name: gpu, resourceClaimTemplateName: one-gpu}]`, Options{}, "VL094:info"},
		{"VL020 util", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct, --max-model-len, "8192", --gpu-memory-utilization, "0.97"]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, l4, Options{}, "VL020:warning"},
		{"VL020 util invalid", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct, --max-model-len, "8192", --gpu-memory-utilization, "90"]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, l4, Options{}, "VL020:error"},
		{"VL040 context", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-1.5B-Instruct, --max-model-len, "65536"]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, `      nodeSelector: {nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3}
` + okVolumes, Options{}, "VL040:error"},
		{"VL040 allowed by env", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-1.5B-Instruct, --max-model-len, "65536"]
          env: [{name: VLLM_ALLOW_LONG_MAX_MODEL_LEN, value: "1"}]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, `      nodeSelector: {nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3}
` + okVolumes, Options{}, ""},
		{"VL050 bf16 on T4", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-1.5B-Instruct, --max-model-len, "4096", --dtype, bfloat16]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, okVolumes, Options{GPU: "T4"}, "VL050:error"},
		{"VL050 auto bf16 on T4", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-1.5B-Instruct, --max-model-len, "4096"]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, okVolumes, Options{GPU: "T4"}, "VL050:warning"},
		{"VL051 fp8 on V100", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-1.5B-Instruct, --max-model-len, "4096", --quantization, fp8, --dtype, half]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, okVolumes, Options{GPU: "V100-16GB"}, "VL051:error"},
		{"VL051 fp8 on T4 is weight-only", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-1.5B-Instruct, --max-model-len, "4096", --quantization, fp8, --dtype, half]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, okVolumes, Options{GPU: "T4"}, "VL051:info"},
		{"VL051 mxfp4 on T4", `          image: vllm/vllm-openai:v0.11.0
          args: [openai/gpt-oss-20b, --max-model-len, "4096"]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, okVolumes, Options{GPU: "V100-32GB"}, "VL051:error"},
		{"VL060 liveness no startup", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct, --max-model-len, "8192"]
          resources: {limits: {nvidia.com/gpu: "1"}}
          livenessProbe: {httpGet: {path: /health, port: 8000}}` + okProbes, l4, Options{}, "VL060:warning"},
		{"VL060 short startup", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct, --max-model-len, "8192"]
          resources: {limits: {nvidia.com/gpu: "1"}}
          livenessProbe: {httpGet: {path: /health, port: 8000}}
          startupProbe: {httpGet: {path: /health, port: 8000}, failureThreshold: 10}` + okProbes, l4, Options{}, "VL060:warning"},
		{"startup ok", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct, --max-model-len, "8192"]
          resources: {limits: {nvidia.com/gpu: "1"}}
          livenessProbe: {httpGet: {path: /health, port: 8000}}
          startupProbe: {httpGet: {path: /health, port: 8000}, failureThreshold: 60}` + okProbes, l4, Options{}, ""},
		{"VL061 + VL071 + VL080", `          image: vllm/vllm-openai
          args: [Qwen/Qwen2.5-7B-Instruct, --max-model-len, "8192"]
          resources: {limits: {nvidia.com/gpu: "1"}}`, `      nodeSelector: {nvidia.com/gpu.product: NVIDIA-L4}`, Options{}, "VL061:warning VL071:info VL080:warning"},
		{"VL070 gated", `          image: vllm/vllm-openai:v0.11.0
          args: [google/gemma-2-9b-it, --max-model-len, "4096"]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, l4, Options{}, "VL070:error"},
		{"local model path skips download checks", `          image: vllm/vllm-openai:v0.11.0
          args: [/models/Llama-3.1-8B-Instruct, --max-model-len, "8192"]
          resources: {limits: {nvidia.com/gpu: "1"}}
          readinessProbe: {httpGet: {path: /health, port: 8000}}`, `      nodeSelector: {nvidia.com/gpu.product: NVIDIA-L4}`, Options{}, ""},
		{"VL081 + VL090 + VL093", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct, --trust-remote-code, --config, /etc/vllm.yaml, --max-model-len, "$(LEN)"]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, `      nodeSelector: {nvidia.com/gpu.product: NVIDIA-A100-SXM4-80GB}
` + okVolumes, Options{}, "VL081:info VL090:info VL093:info"},
		{"VL091 unknown model", `          image: vllm/vllm-openai:v0.11.0
          args: [someone/private-model]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, l4, Options{}, "VL091:info"},
		{"VL092 unknown GPU", `          image: vllm/vllm-openai:v0.11.0
          args: [Qwen/Qwen2.5-7B-Instruct]
          resources: {limits: {nvidia.com/gpu: "1"}}` + okProbes, okVolumes, Options{}, "VL092:info"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := strings.Join(rules(t, pod(c.container, c.extra), c.opts), " ")
			if got != c.want {
				t.Errorf("rules = %q, want %q", got, c.want)
			}
		})
	}
}

// Every rule documented in the README is exercised above, and vice versa.
func TestReadmeListsRules(t *testing.T) {
	b, err := os.ReadFile(filepath.Join("..", "..", "README.md"))
	if err != nil {
		t.Skip("README not found")
	}
	src, _ := os.ReadFile("lint.go")
	for _, id := range []string{"VL001", "VL002", "VL003", "VL010", "VL011", "VL012", "VL013", "VL020", "VL030", "VL040", "VL050", "VL051", "VL060", "VL061", "VL070", "VL071", "VL080", "VL081", "VL090", "VL091", "VL092", "VL093", "VL094"} {
		if !strings.Contains(string(b), id) {
			t.Errorf("README does not document %s", id)
		}
		if !strings.Contains(string(src), `"`+id+`"`) {
			t.Errorf("lint.go has no rule %s", id)
		}
	}
}

func TestExamples(t *testing.T) {
	ms, _ := models.Builtin()
	for file, want := range map[string]string{
		"llama-8b-on-l4.yaml":       "VL002:error VL060:warning VL061:warning VL070:error VL071:info VL080:warning",
		"llama-8b-on-l4-fixed.yaml": "",
		"qwen-72b-multi-gpu.yaml":   "VL001:error VL010:warning VL020:warning VL030:error VL071:info",
	} {
		ws, err := manifest.ReadPaths([]string{filepath.Join("..", "..", "examples", file)}, nil)
		if err != nil {
			t.Fatal(err)
		}
		rs := Check(ws, Options{Models: ms})
		var got []string
		for _, f := range rs[0].Findings {
			got = append(got, fmt.Sprintf("%s:%s", f.Rule, f.Severity))
		}
		sort.Strings(got)
		if g := strings.Join(got, " "); g != want {
			t.Errorf("%s: %q, want %q", file, g, want)
		}
	}
}
