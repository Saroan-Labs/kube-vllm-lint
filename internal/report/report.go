// Package report prints lint results as text, markdown or JSON.
package report

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/saroan-labs/kube-vllm-lint/internal/lint"
	"github.com/saroan-labs/kube-vllm-lint/internal/sizing"
)

// Counts tallies findings by severity.
type Counts struct{ Errors, Warnings, Infos int }

func count(rs []lint.Result) Counts {
	var c Counts
	for _, r := range rs {
		for _, f := range r.Findings {
			switch f.Severity {
			case lint.Error:
				c.Errors++
			case lint.Warning:
				c.Warnings++
			default:
				c.Infos++
			}
		}
	}
	return c
}

// Write prints results in the given format and returns the counts.
func Write(w io.Writer, rs []lint.Result, format string) (Counts, error) {
	c := count(rs)
	switch format {
	case "json":
		if rs == nil {
			rs = []lint.Result{}
		}
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		return c, enc.Encode(struct {
			Results []lint.Result `json:"results"`
			Errors  int           `json:"errors"`
			Warn    int           `json:"warnings"`
			Info    int           `json:"info"`
		}{rs, c.Errors, c.Warnings, c.Infos})
	case "markdown", "md":
		markdown(w, rs, c)
	case "table", "text", "":
		text(w, rs, c)
	default:
		return c, fmt.Errorf("unknown output %q (table, markdown, json)", format)
	}
	return c, nil
}

func gpuLine(r lint.Result) string {
	if r.GPU == "" {
		if r.GPUCount > 0 {
			return fmt.Sprintf("unknown type x%d", r.GPUCount)
		}
		return "none requested"
	}
	return fmt.Sprintf("%s x%d (%s)", r.GPU, r.GPUCount, r.GPUVia)
}

func par(r lint.Result) string {
	s := fmt.Sprintf("TP %d", r.TP)
	if r.PP > 1 {
		s += fmt.Sprintf(" PP %d", r.PP)
	}
	if r.DP > 1 {
		s += fmt.Sprintf(" DP %d", r.DP)
	}
	return s
}

func memLines(s *sizing.Result, maxLen int) []string {
	if s == nil {
		return nil
	}
	out := []string{fmt.Sprintf("memory per GPU: %.1f GiB total, vLLM budget %.1f, weights %.1f, overhead ~%.1f, KV cache %.1f GiB",
		s.TotalGiB, s.BudgetGiB, s.WeightsGiB, s.OverheadGiB, max(s.KVGiB, 0))}
	if s.WeightsFit && !s.NoKV && s.KVBytesPerToken > 0 {
		out = append(out, fmt.Sprintf("KV cache: %d KiB/token, ~%s tokens; max_model_len %d = %.1f full-length requests at once",
			s.KVBytesPerToken/1024, thousands(s.KVTokens), s.MaxModelLen, s.Concurrency))
	}
	for _, n := range s.Notes {
		out = append(out, "note: "+n)
	}
	return out
}

func thousands(n int64) string {
	s := fmt.Sprint(n)
	var b strings.Builder
	for i, c := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(c)
	}
	return b.String()
}

func text(w io.Writer, rs []lint.Result, c Counts) {
	if len(rs) == 0 {
		fmt.Fprintln(w, "No vLLM containers found (looked for `vllm serve`, the api_server module, and vllm/vllm-openai images).")
		return
	}
	for _, r := range rs {
		fmt.Fprintf(w, "%s  container %s  (%s:%d)\n", r.Workload, r.Container, r.File, r.Line)
		model := r.Model
		if model == "" {
			model = "(none)"
		} else if !r.ModelIn {
			model += " (not in table)"
		}
		fmt.Fprintf(w, "  model %s | GPU %s | %s\n", model, gpuLine(r), par(r))
		for _, l := range memLines(r.Sizing, 0) {
			fmt.Fprintf(w, "  %s\n", l)
		}
		if len(r.Findings) == 0 {
			fmt.Fprintln(w, "  ok: no findings")
		}
		for _, f := range r.Findings {
			fmt.Fprintf(w, "  %-7s %s  %s\n", strings.ToUpper(string(f.Severity)), f.Rule, f.Message)
			if f.Fix != "" {
				fmt.Fprintf(w, "                 fix: %s\n", f.Fix)
			}
			if f.Source != "" {
				fmt.Fprintf(w, "                 source: %s\n", f.Source)
			}
		}
		fmt.Fprintln(w)
	}
	fmt.Fprintf(w, "%d vLLM container(s): %d error(s), %d warning(s), %d info\n", len(rs), c.Errors, c.Warnings, c.Infos)
}

func markdown(w io.Writer, rs []lint.Result, c Counts) {
	fmt.Fprintf(w, "### kube-vllm-lint: %d error(s), %d warning(s), %d info\n\n", c.Errors, c.Warnings, c.Infos)
	if len(rs) == 0 {
		fmt.Fprintln(w, "No vLLM containers found.")
		return
	}
	for _, r := range rs {
		fmt.Fprintf(w, "#### `%s` container `%s`\n\n", r.Workload, r.Container)
		fmt.Fprintf(w, "`%s:%d` · model `%s` · GPU %s · %s\n\n", r.File, r.Line, r.Model, gpuLine(r), par(r))
		for _, l := range memLines(r.Sizing, 0) {
			fmt.Fprintf(w, "- %s\n", l)
		}
		if r.Sizing != nil {
			fmt.Fprintln(w)
		}
		if len(r.Findings) == 0 {
			fmt.Fprint(w, "No findings.\n\n")
			continue
		}
		fmt.Fprintln(w, "| Severity | Rule | Finding | Fix |")
		fmt.Fprintln(w, "|---|---|---|---|")
		for _, f := range r.Findings {
			rule := f.Rule
			if f.Source != "" {
				rule = fmt.Sprintf("[%s](%s)", f.Rule, f.Source)
			}
			fmt.Fprintf(w, "| %s | %s | %s | %s |\n", f.Severity, rule, esc(f.Message), esc(f.Fix))
		}
		fmt.Fprintln(w)
	}
}

func esc(s string) string { return strings.ReplaceAll(s, "|", "\\|") }
