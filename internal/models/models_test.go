package models

import "testing"

func TestBuiltinSane(t *testing.T) {
	ms, err := Builtin()
	if err != nil {
		t.Fatal(err)
	}
	if len(ms) < 30 {
		t.Fatalf("only %d models", len(ms))
	}
	seen := map[string]bool{}
	for _, m := range ms {
		if seen[m.ID] {
			t.Errorf("duplicate %s", m.ID)
		}
		seen[m.ID] = true
		if m.Params <= 0 || m.WeightsBytes <= 0 || m.Layers <= 0 || m.HeadDim <= 0 || m.KVHeads <= 0 || m.MaxPositionEmbeddings <= 0 {
			t.Errorf("%s: missing fields %+v", m.ID, m)
		}
		if m.AttentionHeads%m.KVHeads != 0 {
			t.Errorf("%s: %d heads not a multiple of %d KV heads", m.ID, m.AttentionHeads, m.KVHeads)
		}
		if m.Source == "" {
			t.Errorf("%s: no source", m.ID)
		}
	}
}

func TestLookup(t *testing.T) {
	ms, _ := Builtin()
	for in, want := range map[string]string{
		"meta-llama/Llama-3.1-8B-Instruct":      "meta-llama/Llama-3.1-8B-Instruct",
		"META-LLAMA/meta-llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
		"/models/Qwen2.5-7B-Instruct":           "Qwen/Qwen2.5-7B-Instruct",
		"/models/Qwen2.5-7B-Instruct/":          "Qwen/Qwen2.5-7B-Instruct",
	} {
		m, ok := Lookup(ms, in)
		if !ok || m.ID != want {
			t.Errorf("Lookup(%q) = %q, %v", in, m.ID, ok)
		}
	}
	if _, ok := Lookup(ms, "someone/unknown-model"); ok {
		t.Error("unknown model found")
	}
}

func TestKnownFacts(t *testing.T) {
	// Spot checks against the published config.json files.
	ms, _ := Builtin()
	m, _ := Lookup(ms, "meta-llama/Llama-3.1-8B-Instruct")
	if m.Layers != 32 || m.KVHeads != 8 || m.HeadDim != 128 || m.MaxPositionEmbeddings != 131072 {
		t.Errorf("Llama 3.1 8B: %+v", m)
	}
	m, _ = Lookup(ms, "Qwen/Qwen3-32B")
	if m.HeadDim != 128 || m.Hidden != 5120 || m.AttentionHeads != 64 {
		t.Errorf("Qwen3-32B head_dim must come from config, not hidden/heads: %+v", m)
	}
	m, _ = Lookup(ms, "Qwen/Qwen2.5-7B-Instruct")
	if m.SlidingWindow != 0 {
		t.Errorf("Qwen2.5 has use_sliding_window=false: %+v", m)
	}
}
