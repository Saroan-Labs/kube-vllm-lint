package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestCheckExitCodes(t *testing.T) {
	var out bytes.Buffer
	code, err := run([]string{"check", "../../examples/llama-8b-on-l4.yaml"}, nil, &out)
	if err != nil || code != 2 {
		t.Fatalf("broken example: code %d err %v", code, err)
	}
	if !strings.Contains(out.String(), "VL002") {
		t.Errorf("no VL002 in output:\n%s", out.String())
	}
	out.Reset()
	code, err = run([]string{"check", "-f", "../../examples/llama-8b-on-l4-fixed.yaml", "--strict"}, nil, &out)
	if err != nil || code != 0 {
		t.Fatalf("fixed example: code %d err %v\n%s", code, err, out.String())
	}
}

func TestCheckStdinJSON(t *testing.T) {
	in := strings.NewReader(`apiVersion: v1
kind: Pod
metadata: {name: p}
spec:
  containers:
    - {name: c, image: "vllm/vllm-openai:v0.11.0", args: [Qwen/Qwen2.5-7B-Instruct, --max-model-len, "8192"], resources: {limits: {nvidia.com/gpu: "1"}}}
`)
	var out bytes.Buffer
	if _, err := run([]string{"check", "-", "--gpu", "L4", "-o", "json"}, in, &out); err != nil {
		t.Fatal(err)
	}
	var v struct {
		Results []struct {
			GPU    string `json:"gpu"`
			Sizing struct {
				KVTokens int64 `json:"kv_tokens"`
			} `json:"sizing"`
		} `json:"results"`
	}
	if err := json.Unmarshal(out.Bytes(), &v); err != nil {
		t.Fatalf("%v\n%s", err, out.String())
	}
	if len(v.Results) != 1 || v.Results[0].GPU != "L4" || v.Results[0].Sizing.KVTokens == 0 {
		t.Errorf("json: %+v", v)
	}
}

func TestSize(t *testing.T) {
	var out bytes.Buffer
	if _, err := run([]string{"size", "Qwen/Qwen2.5-7B-Instruct", "--gpu", "L4"}, nil, &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "invalid: 28 attention heads don't divide by 8") {
		t.Errorf("size output:\n%s", out.String())
	}
	if _, err := run([]string{"size", "nope/model", "--gpu", "L4"}, nil, &out); err == nil {
		t.Error("unknown model accepted")
	}
}

func TestBadInput(t *testing.T) {
	var out bytes.Buffer
	for _, args := range [][]string{{"check"}, {"check", "x.yaml", "--gpu", "TPUv5"}, {"nope"}, {"size", "--gpu", "L4", "--model-config", "c.json"}} {
		if code, err := run(args, nil, &out); err == nil || code != 1 {
			t.Errorf("%v: code %d err %v", args, code, err)
		}
	}
}

func TestParseParams(t *testing.T) {
	for in, want := range map[string]int64{"8.03B": 8030000000, "350M": 350000000, "70b": 70000000000, "1000": 1000} {
		if got, err := parseParams(in); err != nil || got != want {
			t.Errorf("%s = %d %v", in, got, err)
		}
	}
}
