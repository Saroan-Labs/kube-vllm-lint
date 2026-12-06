// Command kube-vllm-lint checks vLLM deployments on Kubernetes before you
// apply them: will the model fit the GPU, do the parallel sizes match the
// GPUs requested, and will the pod survive its own probes while loading.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/saroan-labs/kube-vllm-lint/internal/gpus"
	"github.com/saroan-labs/kube-vllm-lint/internal/lint"
	"github.com/saroan-labs/kube-vllm-lint/internal/manifest"
	"github.com/saroan-labs/kube-vllm-lint/internal/models"
	"github.com/saroan-labs/kube-vllm-lint/internal/report"
	"github.com/saroan-labs/kube-vllm-lint/internal/sizing"
)

var (
	version = "dev"
	commit  = "none"
)

const usage = `kube-vllm-lint: will this vLLM deployment start, and fit, before you apply it?

Usage:
  kube-vllm-lint check [-f] FILE|DIR|- ... [flags]
  kube-vllm-lint size --model ID --gpu NAME [flags]
  kube-vllm-lint models
  kube-vllm-lint gpus
  kube-vllm-lint version

Commands:
  check    Lint Kubernetes YAML (Deployment, StatefulSet, Pod, Job, ...). Reads
           files and directories; "-" reads stdin, e.g.
             helm template my-release ./chart | kube-vllm-lint check -
  size     How a model fits on a GPU at each tensor parallel size: weights,
           KV cache, the longest context that fits, requests at once.
  models   List the built-in models.
  gpus     List the built-in GPUs.

check flags:
  -f PATH              file, directory or - (repeatable; bare paths work too)
  --gpu NAME           GPU to check against, e.g. L4, A100-80GB, H100 (default:
                       from nodeSelector / node affinity labels)
  --model-config PATH  config.json for a model not in the table (with --model-params)
  --model-params N     its parameter count, e.g. 8.03B
  --overhead-gib N     per-GPU activation + non-torch allowance (default 1.5, 2.0 with TP>1)
  -o FORMAT            table (default), markdown, json
  --strict             exit 2 on warnings too

size flags:
  --model ID, --gpu NAME, --max-model-len N, --gpu-memory-utilization F,
  --kv-cache-dtype auto|fp8, --tp N (default: 1, 2, 4, 8), --quantization fp8,
  --model-config PATH --model-params N, --overhead-gib N, -o table|json

Exit codes: 0 ok, 1 error running the tool, 2 findings at error level (or
warning level with --strict).

Nothing is applied or sent anywhere: the tool reads files and prints.
`

func main() {
	code, err := run(os.Args[1:], os.Stdin, os.Stdout)
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
	}
	os.Exit(code)
}

func run(args []string, stdin io.Reader, out io.Writer) (int, error) {
	if len(args) == 0 {
		fmt.Fprint(out, usage)
		return 1, errors.New("no command")
	}
	switch args[0] {
	case "-h", "--help", "help":
		fmt.Fprint(out, usage)
		return 0, nil
	case "version", "--version":
		fmt.Fprintf(out, "kube-vllm-lint %s (%s)\n", version, commit)
		return 0, nil
	case "check", "lint":
		return cmdCheck(args[1:], stdin, out)
	case "size":
		return cmdSize(args[1:], out)
	case "models":
		return cmdModels(out)
	case "gpus":
		return cmdGPUs(out)
	default:
		return 1, fmt.Errorf("unknown command %q (try --help)", args[0])
	}
}

type multi []string

func (m *multi) String() string     { return strings.Join(*m, ",") }
func (m *multi) Set(v string) error { *m = append(*m, v); return nil }

// parseInterspersed lets positional args sit between flags.
func parseInterspersed(fs *flag.FlagSet, args []string) ([]string, error) {
	var pos []string
	for {
		if err := fs.Parse(args); err != nil {
			return nil, err
		}
		rest := fs.Args()
		if len(rest) == 0 {
			return pos, nil
		}
		pos = append(pos, rest[0])
		args = rest[1:]
	}
}

func loadModelOverride(cfg, params, id string) (*models.Model, error) {
	if cfg == "" {
		if params != "" {
			return nil, errors.New("--model-params needs --model-config")
		}
		return nil, nil
	}
	if params == "" {
		return nil, errors.New("--model-config needs --model-params (config.json has no parameter count)")
	}
	n, err := parseParams(params)
	if err != nil {
		return nil, err
	}
	if id == "" {
		id = cfg
	}
	m, err := models.LoadHFConfigFile(cfg, id, n)
	if err != nil {
		return nil, err
	}
	return &m, nil
}

// parseParams reads "8.03B", "350M", "70b" or a plain integer.
func parseParams(s string) (int64, error) {
	s = strings.TrimSpace(s)
	mult := 1.0
	switch strings.ToUpper(s[len(s)-1:]) {
	case "B":
		mult, s = 1e9, s[:len(s)-1]
	case "M":
		mult, s = 1e6, s[:len(s)-1]
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil || f <= 0 {
		return 0, fmt.Errorf("--model-params %q: want e.g. 8.03B", s)
	}
	return int64(math.Round(f * mult)), nil
}

func cmdCheck(args []string, stdin io.Reader, out io.Writer) (int, error) {
	fs := flag.NewFlagSet("check", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var files multi
	fs.Var(&files, "f", "")
	fs.Var(&files, "filename", "")
	gpu := fs.String("gpu", "", "")
	cfg := fs.String("model-config", "", "")
	params := fs.String("model-params", "", "")
	overhead := fs.Float64("overhead-gib", 0, "")
	output := fs.String("o", "table", "")
	fs.StringVar(output, "output", "table", "")
	strict := fs.Bool("strict", false, "")
	pos, err := parseInterspersed(fs, args)
	if err != nil {
		return 1, fmt.Errorf("%w (try --help)", err)
	}
	files = append(files, pos...)
	if len(files) == 0 {
		return 1, errors.New("no input: pass a file, a directory, or - for stdin")
	}
	if *gpu != "" {
		if _, ok := gpus.Find(*gpu); !ok {
			return 1, fmt.Errorf("unknown --gpu %q; known: %s", *gpu, strings.Join(gpus.Names(), ", "))
		}
	}
	table, err := models.Builtin()
	if err != nil {
		return 1, err
	}
	override, err := loadModelOverride(*cfg, *params, "")
	if err != nil {
		return 1, err
	}
	ws, err := manifest.ReadPaths(files, stdin)
	if err != nil {
		return 1, err
	}
	rs := lint.Check(ws, lint.Options{Models: table, GPU: *gpu, Model: override, OverheadGiB: *overhead})
	c, err := report.Write(out, rs, *output)
	if err != nil {
		return 1, err
	}
	if c.Errors > 0 || (*strict && c.Warnings > 0) {
		return 2, nil
	}
	return 0, nil
}

func cmdSize(args []string, out io.Writer) (int, error) {
	fs := flag.NewFlagSet("size", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	model := fs.String("model", "", "")
	gpu := fs.String("gpu", "", "")
	maxLen := fs.String("max-model-len", "", "")
	util := fs.Float64("gpu-memory-utilization", 0.9, "")
	kvDtype := fs.String("kv-cache-dtype", "auto", "")
	quant := fs.String("quantization", "", "")
	tp := fs.Int("tp", 0, "")
	fs.IntVar(tp, "tensor-parallel-size", 0, "")
	cfg := fs.String("model-config", "", "")
	params := fs.String("model-params", "", "")
	overhead := fs.Float64("overhead-gib", 0, "")
	output := fs.String("o", "table", "")
	pos, err := parseInterspersed(fs, args)
	if err != nil {
		return 1, fmt.Errorf("%w (try --help)", err)
	}
	if *model == "" && len(pos) > 0 {
		*model = pos[0]
	}
	if *gpu == "" {
		return 1, fmt.Errorf("--gpu is required; known: %s", strings.Join(gpus.Names(), ", "))
	}
	g, ok := gpus.Find(*gpu)
	if !ok {
		return 1, fmt.Errorf("unknown --gpu %q; known: %s", *gpu, strings.Join(gpus.Names(), ", "))
	}
	var m models.Model
	if ov, err := loadModelOverride(*cfg, *params, *model); err != nil {
		return 1, err
	} else if ov != nil {
		m = *ov
	} else {
		table, err := models.Builtin()
		if err != nil {
			return 1, err
		}
		var found bool
		if m, found = models.Lookup(table, *model); !found {
			return 1, fmt.Errorf("model %q not in the table (see `kube-vllm-lint models`, or pass --model-config and --model-params)", *model)
		}
	}
	ml := 0
	if *maxLen != "" {
		var okLen bool
		if ml, okLen = parseHuman(*maxLen); !okLen {
			return 1, fmt.Errorf("--max-model-len %q is not a number", *maxLen)
		}
	}
	tps := []int{1, 2, 4, 8}
	if *tp > 0 {
		tps = []int{*tp}
	}
	type row struct {
		TP     int           `json:"tensor_parallel_size"`
		Valid  string        `json:"invalid_reason,omitempty"`
		Result sizing.Result `json:"result"`
	}
	var rows []row
	for _, t := range tps {
		rw := row{TP: t}
		if m.AttentionHeads%t != 0 {
			rw.Valid = fmt.Sprintf("%d attention heads don't divide by %d", m.AttentionHeads, t)
		}
		rw.Result = sizing.Estimate(sizing.Input{Model: m, GPU: g, TP: t, PP: 1, GPUMemUtil: *util,
			MaxModelLen: ml, KVCacheDtype: *kvDtype, Quantization: *quant, OverheadGiB: *overhead})
		rows = append(rows, rw)
	}
	if *output == "json" {
		enc := json.NewEncoder(out)
		enc.SetIndent("", "  ")
		return 0, enc.Encode(struct {
			Model string `json:"model"`
			GPU   string `json:"gpu"`
			Rows  []row  `json:"options"`
		}{m.ID, g.Name, rows})
	}
	ctx := ml
	if ctx == 0 {
		ctx = m.MaxPositionEmbeddings
	}
	fmt.Fprintf(out, "%s on %s (%.1f GiB, utilization %.2f), max_model_len %d\n\n", m.ID, g.Name, g.MemGiB(), *util, ctx)
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "TP\tGPUs\tweights/GPU\tKV cache/GPU\tKV tokens\tlongest context\trequests at max_model_len\tverdict")
	for _, rw := range rows {
		s := rw.Result
		verdict := "fits"
		switch {
		case rw.Valid != "":
			verdict = "invalid: " + rw.Valid
		case !s.WeightsFit:
			verdict = "weights don't fit"
		case s.NoKV:
			verdict = "weights fit (KV not estimated)"
		case !s.KVFits && s.UpperBound:
			verdict = "maybe (sliding window)"
		case !s.KVFits:
			verdict = "KV too small for max_model_len"
		}
		if !s.WeightsFit || rw.Valid != "" {
			fmt.Fprintf(tw, "%d\t%d\t%.1f GiB\t-\t-\t-\t-\t%s\n", rw.TP, rw.TP, s.WeightsGiB, verdict)
			continue
		}
		fmt.Fprintf(tw, "%d\t%d\t%.1f GiB\t%.1f GiB\t%d\t%d\t%.1f\t%s\n", rw.TP, rw.TP, s.WeightsGiB, s.KVGiB, s.KVTokens, s.MaxLenThatFits, s.Concurrency, verdict)
	}
	tw.Flush()
	if len(rows) > 0 && len(rows[0].Result.Notes) > 0 {
		fmt.Fprintln(out)
		for _, n := range rows[0].Result.Notes {
			fmt.Fprintln(out, "note:", n)
		}
	}
	fmt.Fprintf(out, "\nEstimate: overhead per GPU ~%.1f GiB (TP 1) / ~%.1f GiB (TP>1); vLLM's startup log has the measured numbers.\n",
		sizing.DefaultOverheadGiB(1), sizing.DefaultOverheadGiB(2))
	return 0, nil
}

func parseHuman(s string) (int, bool) {
	mult := 1
	switch s[len(s)-1] {
	case 'k':
		mult, s = 1000, s[:len(s)-1]
	case 'K':
		mult, s = 1024, s[:len(s)-1]
	}
	n, err := strconv.Atoi(s)
	return n * mult, err == nil && n > 0
}

func cmdModels(out io.Writer) (int, error) {
	table, err := models.Builtin()
	if err != nil {
		return 1, err
	}
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "MODEL\tPARAMS\tWEIGHTS\tLAYERS\tKV HEADS\tHEAD DIM\tMAX CONTEXT\tNOTES")
	for _, m := range table {
		var notes []string
		if m.Quant != "" {
			notes = append(notes, m.Quant)
		}
		if m.Gated {
			notes = append(notes, "gated")
		}
		if m.SlidingWindow > 0 {
			notes = append(notes, "sliding window")
		}
		w := float64(m.Params) * 2
		if m.Quantized() {
			w = float64(m.WeightsBytes)
		}
		fmt.Fprintf(tw, "%s\t%.1fB\t%.1f GiB\t%d\t%d\t%d\t%d\t%s\n", m.ID, float64(m.Params)/1e9, w/sizing.GiB, m.Layers, m.KVHeads, m.HeadDim, m.MaxPositionEmbeddings, strings.Join(notes, ", "))
	}
	return 0, tw.Flush()
}

func cmdGPUs(out io.Writer) (int, error) {
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "GPU\tMEMORY\tCOMPUTE CAPABILITY\tBF16\tFP8 COMPUTE")
	yn := map[bool]string{true: "yes", false: "no"}
	for _, g := range gpus.Table {
		fmt.Fprintf(tw, "%s\t%.1f GiB\t%.1f\t%s\t%s\n", g.Name, g.MemGiB(), g.CC, yn[g.BF16()], yn[g.FP8Compute()])
	}
	return 0, tw.Flush()
}
