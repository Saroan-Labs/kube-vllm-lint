// Package models holds the architecture facts the linter needs about a model:
// size of the weights, and the shape of the KV cache. The built-in table is
// generated from each model's Hugging Face config.json by cmd/gen-models.
package models

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"

	"go.yaml.in/yaml/v3"
)

// Model describes one model as vLLM will load it.
type Model struct {
	ID      string   `yaml:"id" json:"id"`
	Aliases []string `yaml:"aliases,omitempty" json:"aliases,omitempty"`
	Gated   bool     `yaml:"gated,omitempty" json:"gated,omitempty"`
	Arch    string   `yaml:"arch" json:"arch"`

	// Params is the total parameter count (all experts for MoE models).
	Params int64 `yaml:"params" json:"params"`
	// WeightsBytes is the size of the safetensors files in the repo. Used for
	// pre-quantized repos, where Params times bytes-per-param is wrong.
	WeightsBytes int64  `yaml:"weights_bytes" json:"weights_bytes"`
	Dtype        string `yaml:"dtype" json:"dtype"`
	// Quant is the repo's quantization_config.quant_method, empty if none.
	Quant string `yaml:"quant,omitempty" json:"quant,omitempty"`

	Layers                int `yaml:"layers" json:"layers"`
	AttentionHeads        int `yaml:"attention_heads" json:"attention_heads"`
	KVHeads               int `yaml:"kv_heads" json:"kv_heads"`
	HeadDim               int `yaml:"head_dim" json:"head_dim"`
	Hidden                int `yaml:"hidden" json:"hidden"`
	Vocab                 int `yaml:"vocab" json:"vocab"`
	MaxPositionEmbeddings int `yaml:"max_position_embeddings" json:"max_position_embeddings"`

	// SlidingWindow > 0 means some or all layers use sliding-window
	// attention, so a full-attention KV estimate is an upper bound.
	SlidingWindow int `yaml:"sliding_window,omitempty" json:"sliding_window,omitempty"`
	// MLA marks multi-head latent attention (DeepSeek V2/V3 style): the KV
	// cache has a different shape and the estimate here does not apply.
	MLA bool `yaml:"mla,omitempty" json:"mla,omitempty"`

	Source string `yaml:"source" json:"source"`
}

// Quantized reports whether the repo ships pre-quantized weights.
func (m Model) Quantized() bool { return m.Quant != "" }

//go:embed data/models.yaml
var builtinYAML []byte

// Builtin returns the embedded model table.
func Builtin() ([]Model, error) {
	var ms []Model
	if err := yaml.Unmarshal(builtinYAML, &ms); err != nil {
		return nil, fmt.Errorf("embedded models.yaml: %w", err)
	}
	return ms, nil
}

// Lookup finds a model by Hugging Face id or alias, case-insensitively.
// A local path such as /models/Llama-3.1-8B-Instruct matches on its last
// element when that is unambiguous.
func Lookup(ms []Model, id string) (Model, bool) {
	want := strings.ToLower(strings.TrimSuffix(strings.TrimSpace(id), "/"))
	if want == "" {
		return Model{}, false
	}
	for _, m := range ms {
		for _, n := range append([]string{m.ID}, m.Aliases...) {
			if strings.ToLower(n) == want {
				return m, true
			}
		}
	}
	// Fall back to the last path element: "/models/Qwen2.5-7B-Instruct" or
	// "s3://bucket/Qwen/Qwen2.5-7B-Instruct".
	base := want[strings.LastIndex(want, "/")+1:]
	var hit []Model
	for _, m := range ms {
		for _, n := range append([]string{m.ID}, m.Aliases...) {
			n = strings.ToLower(n)
			if n[strings.LastIndex(n, "/")+1:] == base {
				hit = append(hit, m)
				break
			}
		}
	}
	if len(hit) == 1 {
		return hit[0], true
	}
	return Model{}, false
}

// IDs returns the sorted ids of a model table.
func IDs(ms []Model) []string {
	out := make([]string, 0, len(ms))
	for _, m := range ms {
		out = append(out, m.ID)
	}
	sort.Strings(out)
	return out
}

// HFConfig is the subset of a Hugging Face config.json that we read.
// Multimodal models nest the language model under text_config.
type HFConfig struct {
	Architectures         []string `json:"architectures"`
	ModelType             string   `json:"model_type"`
	TorchDtype            string   `json:"torch_dtype"`
	Dtype                 string   `json:"dtype"`
	HiddenSize            int      `json:"hidden_size"`
	NumHiddenLayers       int      `json:"num_hidden_layers"`
	NumAttentionHeads     int      `json:"num_attention_heads"`
	NumKeyValueHeads      *int     `json:"num_key_value_heads"`
	HeadDim               *int     `json:"head_dim"`
	VocabSize             int      `json:"vocab_size"`
	MaxPositionEmbeddings int      `json:"max_position_embeddings"`
	SlidingWindow         *int     `json:"sliding_window"`
	UseSlidingWindow      *bool    `json:"use_sliding_window"`
	LayerTypes            []string `json:"layer_types"`
	KVLoraRank            *int     `json:"kv_lora_rank"`
	QuantizationConfig    *struct {
		Method string `json:"quant_method"`
	} `json:"quantization_config"`
	TextConfig *HFConfig `json:"text_config"`
}

// FromHFConfig builds a Model from a parsed config.json. Params and
// WeightsBytes are not in config.json; pass them if known (0 otherwise).
func FromHFConfig(id string, c HFConfig, params, weightsBytes int64) (Model, error) {
	arch := ""
	if len(c.Architectures) > 0 {
		arch = c.Architectures[0]
	}
	quant := ""
	if c.QuantizationConfig != nil {
		quant = c.QuantizationConfig.Method
	}
	dtype := firstNonEmpty(c.TorchDtype, c.Dtype)
	t := c
	if c.TextConfig != nil && c.TextConfig.NumHiddenLayers > 0 {
		t = *c.TextConfig
		dtype = firstNonEmpty(dtype, t.TorchDtype, t.Dtype)
		if quant == "" && t.QuantizationConfig != nil {
			quant = t.QuantizationConfig.Method
		}
	}
	m := Model{
		ID: id, Arch: arch, Params: params, WeightsBytes: weightsBytes,
		Dtype: dtype, Quant: quant,
		Layers: t.NumHiddenLayers, AttentionHeads: t.NumAttentionHeads,
		Hidden: t.HiddenSize, Vocab: t.VocabSize,
		MaxPositionEmbeddings: t.MaxPositionEmbeddings,
		MLA:                   t.KVLoraRank != nil,
	}
	m.KVHeads = m.AttentionHeads
	if t.NumKeyValueHeads != nil && *t.NumKeyValueHeads > 0 {
		m.KVHeads = *t.NumKeyValueHeads
	}
	if t.HeadDim != nil && *t.HeadDim > 0 {
		m.HeadDim = *t.HeadDim
	} else if m.AttentionHeads > 0 {
		m.HeadDim = m.Hidden / m.AttentionHeads
	}
	sliding := t.SlidingWindow != nil && *t.SlidingWindow > 0
	if t.UseSlidingWindow != nil && !*t.UseSlidingWindow {
		sliding = false
	}
	if sliding {
		m.SlidingWindow = *t.SlidingWindow
	}
	if m.Layers == 0 || m.AttentionHeads == 0 || m.HeadDim == 0 {
		return m, fmt.Errorf("%s: config.json lacks num_hidden_layers, num_attention_heads or head size", id)
	}
	return m, nil
}

// LoadHFConfigFile reads a local config.json for a model not in the table.
// config.json has no parameter count, so the caller supplies it.
func LoadHFConfigFile(path, id string, params int64) (Model, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Model{}, err
	}
	var c HFConfig
	if err := json.Unmarshal(b, &c); err != nil {
		return Model{}, fmt.Errorf("%s: %w", path, err)
	}
	m, err := FromHFConfig(id, c, params, 0)
	if err != nil {
		return m, err
	}
	m.Source = path
	return m, nil
}

func firstNonEmpty(s ...string) string {
	for _, v := range s {
		if v != "" {
			return v
		}
	}
	return ""
}
