// Package vllmargs finds a vLLM server command in a container's command and
// args, and parses its flags the way vLLM's argument parser would.
package vllmargs

import (
	"regexp"
	"strconv"
	"strings"
)

// Args is a parsed vLLM command line.
type Args struct {
	Model string
	// Flags maps normalised flag names (no dashes, "-" not "_") to values.
	// Boolean flags map to "true".
	Flags map[string]string
	// Unresolved lists flag values that reference an env var we could not
	// resolve, e.g. "--max-model-len $(MAX_LEN)".
	Unresolved []string
	// Via says how vLLM was found: "vllm serve", "api_server", "image entrypoint".
	Via string
}

// Has reports whether a flag was given.
func (a Args) Has(name string) bool { _, ok := a.Flags[name]; return ok }

// Int returns an integer flag, or def if absent. ok is false if the value
// is present but not a number (e.g. an unresolved env var).
func (a Args) Int(name string, def int) (int, bool) {
	v, has := a.Flags[name]
	if !has {
		return def, true
	}
	n, ok := ParseHumanInt(v)
	if !ok {
		return def, false
	}
	return n, true
}

// Float returns a float flag, or def if absent.
func (a Args) Float(name string, def float64) (float64, bool) {
	v, has := a.Flags[name]
	if !has {
		return def, true
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		return def, false
	}
	return f, true
}

// ParseHumanInt parses vLLM's human-readable integers: "32768", "32k"
// (x1000), "32K" (x1024), "1m", "1M".
func ParseHumanInt(s string) (int, bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, false
	}
	mult := 1
	switch s[len(s)-1] {
	case 'k':
		mult = 1000
	case 'K':
		mult = 1024
	case 'm':
		mult = 1000 * 1000
	case 'M':
		mult = 1024 * 1024
	}
	if mult != 1 {
		s = s[:len(s)-1]
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, false
	}
	return int(f * float64(mult)), true
}

var aliases = map[string]string{
	"tp": "tensor-parallel-size",
	"pp": "pipeline-parallel-size",
	"dp": "data-parallel-size",
	"q":  "quantization",
}

// boolFlags take no value. A positional model after one of these must not
// be read as its value.
var boolFlags = map[string]bool{
	"enforce-eager": true, "trust-remote-code": true, "enable-prefix-caching": true,
	"no-enable-prefix-caching": true, "disable-log-requests": true, "disable-log-stats": true,
	"enable-log-requests": true, "enable-chunked-prefill": true, "no-enable-chunked-prefill": true,
	"enable-auto-tool-choice": true, "disable-custom-all-reduce": true, "enable-lora": true,
	"disable-frontend-multiprocessing": true, "enable-expert-parallel": true, "enable-sleep-mode": true,
	"async-scheduling": true, "headless": true, "disable-sliding-window": true,
	"enable-prompt-tokens-details": true, "enable-server-load-tracking": true, "disable-fastapi-docs": true,
	"enable-request-id-headers": true, "disable-uvicorn-access-log": true, "enable-reasoning": true,
	"enable-force-include-usage": true, "skip-tokenizer-init": true, "enable-eplb": true,
}

var shells = map[string]bool{"sh": true, "bash": true, "/bin/sh": true, "/bin/bash": true, "/usr/bin/env": false, "ash": true, "dash": true, "zsh": true}

// Find looks for a vLLM server in a container. env holds the container's
// literal env values for $(VAR), $VAR and ${VAR} expansion.
func Find(image string, command, args []string, env map[string]string) (Args, bool) {
	all := append(append([]string{}, command...), args...)

	// sh -c "pip install x && exec vllm serve ...": take the script.
	if len(all) >= 2 && shells[all[0]] {
		for i := 1; i < len(all)-1; i++ {
			if strings.HasPrefix(all[i], "-") && strings.Contains(all[i], "c") {
				return findInScript(strings.Join(all[i+1:], " "), env)
			}
		}
	}
	all = expandAll(all, env)
	if a, ok := findInTokens(all, env); ok {
		return a, true
	}
	// vllm/vllm-openai images: the entrypoint is vllm serve (older images:
	// the api_server module), so args alone are its flags.
	if len(command) == 0 && isVLLMImage(image) {
		a := parse(expandAll(args, env), "image entrypoint", env)
		return a, true
	}
	return Args{}, false
}

func isVLLMImage(image string) bool {
	repo := strings.ToLower(image)
	if i := strings.LastIndex(repo, "@"); i >= 0 {
		repo = repo[:i]
	}
	if i := strings.LastIndex(repo, ":"); i > strings.LastIndex(repo, "/") {
		repo = repo[:i]
	}
	return strings.HasSuffix(repo, "vllm/vllm-openai") || strings.HasSuffix(repo, "/vllm-openai") ||
		strings.HasSuffix(repo, "vllm/vllm-openai-cu130")
}

func findInScript(script string, env map[string]string) (Args, bool) {
	for _, seg := range splitCommands(script) {
		toks := expandAll(shellSplit(seg), env)
		if a, ok := findInTokens(toks, env); ok {
			return a, true
		}
	}
	return Args{}, false
}

func findInTokens(t []string, env map[string]string) (Args, bool) {
	for i, tok := range t {
		base := tok[strings.LastIndex(tok, "/")+1:]
		if base == "vllm" && i+1 < len(t) && t[i+1] == "serve" {
			return parse(t[i+2:], "vllm serve", env), true
		}
		if tok == "vllm.entrypoints.openai.api_server" {
			return parse(t[i+1:], "api_server", env), true
		}
	}
	return Args{}, false
}

func parse(t []string, via string, env map[string]string) Args {
	a := Args{Flags: map[string]string{}, Via: via}
	for i := 0; i < len(t); i++ {
		tok := t[i]
		if !strings.HasPrefix(tok, "-") || isNumber(tok) {
			if a.Model == "" {
				a.Model = tok
			}
			continue
		}
		name := strings.TrimLeft(tok, "-")
		val, hasEq := "", false
		if j := strings.IndexByte(name, '='); j >= 0 {
			name, val, hasEq = name[:j], name[j+1:], true
		}
		name = strings.ReplaceAll(name, "_", "-")
		if full, ok := aliases[name]; ok {
			name = full
		}
		if !hasEq {
			if boolFlags[name] || i+1 >= len(t) || (strings.HasPrefix(t[i+1], "-") && !isNumber(t[i+1])) {
				val = "true"
			} else {
				val = t[i+1]
				i++
			}
		}
		if strings.Contains(val, "$") {
			a.Unresolved = append(a.Unresolved, "--"+name+" "+val)
		}
		a.Flags[name] = val
	}
	if m, ok := a.Flags["model"]; ok && a.Model == "" {
		a.Model = m
	}
	return a
}

func isNumber(s string) bool {
	_, err := strconv.ParseFloat(s, 64)
	return err == nil
}

var envRef = regexp.MustCompile(`\$\(([A-Za-z_][A-Za-z0-9_]*)\)|\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)`)

func expandAll(t []string, env map[string]string) []string {
	out := make([]string, len(t))
	for i, s := range t {
		out[i] = envRef.ReplaceAllStringFunc(s, func(m string) string {
			sm := envRef.FindStringSubmatch(m)
			name := sm[1] + sm[2] + sm[3]
			if v, ok := env[name]; ok {
				return v
			}
			return m
		})
	}
	return out
}

// splitCommands splits a shell script on ;, &&, ||, | and newlines, outside quotes.
func splitCommands(s string) []string {
	var out []string
	var cur strings.Builder
	var q byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case q != 0:
			if c == q {
				q = 0
			}
			cur.WriteByte(c)
		case c == '\'' || c == '"':
			q = c
			cur.WriteByte(c)
		case c == ';' || c == '\n' || c == '|' || (c == '&' && i+1 < len(s) && s[i+1] == '&'):
			out = append(out, cur.String())
			cur.Reset()
			if (c == '&' || c == '|') && i+1 < len(s) && s[i+1] == c {
				i++
			}
		case c == '\\' && i+1 < len(s) && s[i+1] == '\n':
			i++ // line continuation
			cur.WriteByte(' ')
		default:
			cur.WriteByte(c)
		}
	}
	return append(out, cur.String())
}

// shellSplit splits words, honouring single and double quotes and
// backslash escapes. It drops a leading "exec".
func shellSplit(s string) []string {
	var out []string
	var cur strings.Builder
	in, q := false, byte(0)
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case q != 0:
			if c == q {
				q = 0
			} else {
				cur.WriteByte(c)
			}
		case c == '\'' || c == '"':
			q, in = c, true
		case c == '\\' && i+1 < len(s):
			i++
			cur.WriteByte(s[i])
			in = true
		case c == ' ' || c == '\t' || c == '\n':
			if in {
				out = append(out, cur.String())
				cur.Reset()
				in = false
			}
		default:
			cur.WriteByte(c)
			in = true
		}
	}
	if in {
		out = append(out, cur.String())
	}
	if len(out) > 0 && out[0] == "exec" {
		out = out[1:]
	}
	return out
}
