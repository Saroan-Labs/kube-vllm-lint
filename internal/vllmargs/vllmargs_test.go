package vllmargs

import (
	"reflect"
	"testing"
)

func TestFind(t *testing.T) {
	env := map[string]string{"MAX_LEN": "8192", "MODEL": "Qwen/Qwen2.5-7B-Instruct"}
	cases := []struct {
		name          string
		image         string
		command, args []string
		model, via    string
		flags         map[string]string
	}{
		{"vllm serve positional", "img", []string{"vllm", "serve"}, []string{"Qwen/Qwen2.5-7B-Instruct", "--max-model-len", "4096"},
			"Qwen/Qwen2.5-7B-Instruct", "vllm serve", map[string]string{"max-model-len": "4096"}},
		{"image entrypoint, args only", "vllm/vllm-openai:v0.11.0", nil, []string{"meta-llama/Llama-3.1-8B-Instruct", "--tensor-parallel-size=2"},
			"meta-llama/Llama-3.1-8B-Instruct", "image entrypoint", map[string]string{"tensor-parallel-size": "2"}},
		{"api_server module with --model", "img", []string{"python3", "-m", "vllm.entrypoints.openai.api_server"}, []string{"--model", "m/x", "--gpu_memory_utilization", "0.85"},
			"m/x", "api_server", map[string]string{"model": "m/x", "gpu-memory-utilization": "0.85"}},
		{"sh -c script with && and env", "img", []string{"/bin/sh", "-c"}, []string{"pip install x && \\\nexec vllm serve $(MODEL) --max-model-len ${MAX_LEN} -tp 2"},
			"Qwen/Qwen2.5-7B-Instruct", "vllm serve", map[string]string{"max-model-len": "8192", "tensor-parallel-size": "2"}},
		{"bool flag before positional", "img", []string{"vllm", "serve", "--enforce-eager", "m/y"}, nil,
			"m/y", "vllm serve", map[string]string{"enforce-eager": "true"}},
		{"trailing bool flag", "img", []string{"vllm"}, []string{"serve", "m/z", "--trust-remote-code"},
			"m/z", "vllm serve", map[string]string{"trust-remote-code": "true"}},
		{"full path to vllm", "img", []string{"/opt/venv/bin/vllm", "serve", "m/p"}, nil, "m/p", "vllm serve", map[string]string{}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			a, ok := Find(c.image, c.command, c.args, env)
			if !ok {
				t.Fatal("not found")
			}
			if a.Model != c.model || a.Via != c.via {
				t.Errorf("model %q via %q, want %q via %q", a.Model, a.Via, c.model, c.via)
			}
			if !reflect.DeepEqual(a.Flags, c.flags) {
				t.Errorf("flags %v, want %v", a.Flags, c.flags)
			}
		})
	}
}

func TestNotVLLM(t *testing.T) {
	if _, ok := Find("nginx:1.27", nil, []string{"nginx", "-g", "daemon off;"}, nil); ok {
		t.Error("nginx detected as vLLM")
	}
	if _, ok := Find("busybox", []string{"sh", "-c", "echo vllm"}, nil, nil); ok {
		t.Error("echo vllm detected as vLLM")
	}
}

func TestUnresolved(t *testing.T) {
	a, _ := Find("img", []string{"vllm", "serve", "m", "--max-model-len", "$(NOPE)"}, nil, nil)
	if len(a.Unresolved) != 1 {
		t.Fatalf("unresolved = %v", a.Unresolved)
	}
	if _, ok := a.Int("max-model-len", 0); ok {
		t.Error("unresolved value parsed as int")
	}
}

func TestParseHumanInt(t *testing.T) {
	for in, want := range map[string]int{"32768": 32768, "32k": 32000, "32K": 32768, "1M": 1 << 20, "1m": 1000000} {
		if got, ok := ParseHumanInt(in); !ok || got != want {
			t.Errorf("%s = %d, want %d", in, got, want)
		}
	}
	if _, ok := ParseHumanInt("auto"); ok {
		t.Error("auto parsed")
	}
}
