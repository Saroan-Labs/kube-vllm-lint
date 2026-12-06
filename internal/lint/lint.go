// Package lint checks vLLM containers in Kubernetes manifests for settings
// that stop the server from starting, waste GPUs, or slow cold starts.
package lint

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/saroan-labs/kube-vllm-lint/internal/gpus"
	"github.com/saroan-labs/kube-vllm-lint/internal/manifest"
	"github.com/saroan-labs/kube-vllm-lint/internal/models"
	"github.com/saroan-labs/kube-vllm-lint/internal/sizing"
	"github.com/saroan-labs/kube-vllm-lint/internal/vllmargs"
)

type Severity string

const (
	Error   Severity = "error"
	Warning Severity = "warning"
	Info    Severity = "info"
)

func (s Severity) rank() int {
	switch s {
	case Error:
		return 0
	case Warning:
		return 1
	}
	return 2
}

// Finding is one problem.
type Finding struct {
	Rule     string   `json:"rule"`
	Severity Severity `json:"severity"`
	Message  string   `json:"message"`
	Fix      string   `json:"fix,omitempty"`
	Source   string   `json:"source,omitempty"`
}

// Result is the outcome for one vLLM container.
type Result struct {
	Workload  string             `json:"workload"`
	File      string             `json:"file"`
	Line      int                `json:"line"`
	Container string             `json:"container"`
	Model     string             `json:"model"`
	ModelIn   bool               `json:"model_known"`
	GPU       string             `json:"gpu,omitempty"`
	GPUVia    string             `json:"gpu_via,omitempty"`
	GPUCount  int                `json:"gpus_requested"`
	TP        int                `json:"tensor_parallel_size"`
	PP        int                `json:"pipeline_parallel_size"`
	DP        int                `json:"data_parallel_size"`
	Sizing    *sizing.Result     `json:"sizing,omitempty"`
	Findings  []Finding          `json:"findings"`
	args      vllmargs.Args      `json:"-"`
	gpu       *gpus.GPU          `json:"-"`
	model     *models.Model      `json:"-"`
	c         manifest.Container `json:"-"`
	w         manifest.Workload  `json:"-"`
}

// Options change how containers are checked.
type Options struct {
	Models []models.Model
	// GPU overrides what the node selectors say.
	GPU string
	// Model overrides the built-in table (from --model-config).
	Model *models.Model
	// OverheadGiB overrides the per-GPU activation allowance.
	OverheadGiB float64
}

// Sources cited by findings.
const (
	srcEngineArgs   = "https://docs.vllm.ai/en/latest/configuration/engine_args.html"
	srcMemory       = "https://docs.vllm.ai/en/latest/configuration/conserving_memory.html"
	srcKVCheck      = "https://github.com/vllm-project/vllm/blob/b338d2085f78c39e0085b80daf79ba70f7021fc0/vllm/v1/core/kv_cache_planning.py#L99-L138"
	srcAutoFit      = "https://github.com/vllm-project/vllm/blob/b338d2085f78c39e0085b80daf79ba70f7021fc0/vllm/v1/core/kv_cache_planning.py#L1162-L1295"
	srcTPHeads      = "https://github.com/vllm-project/vllm/blob/b338d2085f78c39e0085b80daf79ba70f7021fc0/vllm/config/model.py#L1692-L1699"
	srcBF16         = "https://github.com/vllm-project/vllm/blob/b338d2085f78c39e0085b80daf79ba70f7021fc0/vllm/platforms/cuda.py#L700-L716"
	srcAutoDtype    = "https://github.com/vllm-project/vllm/blob/b338d2085f78c39e0085b80daf79ba70f7021fc0/vllm/config/model.py#L2695-L2737"
	srcLongLen      = "https://github.com/vllm-project/vllm/blob/b338d2085f78c39e0085b80daf79ba70f7021fc0/vllm/envs.py#L1167-L1174"
	srcParallel     = "https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html"
	srcK8s          = "https://docs.vllm.ai/en/latest/deployment/k8s.html"
	srcProbes       = "https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/"
	srcMIG          = "https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html"
	srcFP8Marlin    = "https://github.com/vllm-project/vllm/blob/b338d2085f78c39e0085b80daf79ba70f7021fc0/vllm/model_executor/kernels/linear/scaled_mm/marlin.py#L36-L46"
	srcMXFP4        = "https://github.com/vllm-project/vllm/blob/b338d2085f78c39e0085b80daf79ba70f7021fc0/vllm/model_executor/layers/quantization/mxfp4.py#L80-L81"
	srcGated        = "https://huggingface.co/docs/hub/models-gated"
	srcColdstart    = "https://github.com/saroan-labs/kube-llm-coldstart"
	srcDRA          = "https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/"
	minLoadSeconds  = 300
	borderlineRatio = 0.10
)

// Check finds vLLM containers in the workloads and lints each one.
func Check(ws []manifest.Workload, o Options) []Result {
	var out []Result
	for _, w := range ws {
		for _, c := range w.Pod.Containers {
			env := map[string]string{}
			for _, e := range c.Env {
				if e.ValueFrom == nil {
					env[e.Name] = e.Value
				}
			}
			a, ok := vllmargs.Find(c.Image, c.Command, c.Args, env)
			if !ok {
				continue
			}
			r := Result{Workload: w.Ref(), File: w.File, Line: w.Line, Container: c.Name, args: a, c: c, w: w}
			check(&r, o)
			sort.SliceStable(r.Findings, func(i, j int) bool {
				if r.Findings[i].Severity.rank() != r.Findings[j].Severity.rank() {
					return r.Findings[i].Severity.rank() < r.Findings[j].Severity.rank()
				}
				return r.Findings[i].Rule < r.Findings[j].Rule
			})
			out = append(out, r)
		}
	}
	return out
}

func (r *Result) add(rule string, sev Severity, src, fix, format string, args ...any) {
	r.Findings = append(r.Findings, Finding{Rule: rule, Severity: sev, Message: fmt.Sprintf(format, args...), Fix: fix, Source: src})
}

func check(r *Result, o Options) {
	a, c := r.args, r.c
	r.Model = a.Model

	for _, u := range a.Unresolved {
		r.add("VL093", Info, "", "Set the env var with a literal value in the container, or pass the flag directly.",
			"Flag value %q refers to an env var this tool can't resolve; checks that need it use vLLM's default.", u)
	}
	if a.Has("config") {
		r.add("VL090", Info, srcEngineArgs, "", "Flags in --config %s are not read; checks use only the command line.", a.Flags["config"])
	}

	// Parallelism.
	tp, okTP := a.Int("tensor-parallel-size", 1)
	pp, okPP := a.Int("pipeline-parallel-size", 1)
	dp, okDP := a.Int("data-parallel-size", 1)
	if !okTP || !okPP || !okDP {
		tp, pp, dp = max(tp, 1), max(pp, 1), max(dp, 1)
	}
	r.TP, r.PP, r.DP = tp, pp, dp

	// Model.
	var m models.Model
	known := false
	switch {
	case o.Model != nil:
		m, known = *o.Model, true
	case a.Model == "":
		r.add("VL091", Warning, srcEngineArgs, "Pass the model: `vllm serve <model>` or `--model <model>`.",
			"No model given; vLLM falls back to its built-in default model, which is almost certainly not what you meant.")
	default:
		m, known = models.Lookup(o.Models, a.Model)
		if !known {
			r.add("VL091", Info, "", "Pass --model-config config.json --model-params 8.03B for this model, or open an issue to add it to the table.",
				"Model %q is not in the built-in table, so memory checks were skipped.", a.Model)
		}
	}
	if known {
		r.ModelIn = true
		r.model = &m
	}

	// GPUs requested.
	gpuCount, mig := gpuRequest(c)
	r.GPUCount = gpuCount
	draClaims := len(r.w.Pod.ResourceClaims) > 0 || len(c.Resources.Claims) > 0
	switch {
	case gpuCount == 0 && draClaims:
		r.add("VL094", Info, srcDRA, "", "GPUs come from a DRA resource claim; GPU count checks were skipped.")
	case gpuCount == 0:
		r.add("VL013", Error, srcK8s, fmt.Sprintf("Add `resources.limits: {nvidia.com/gpu: \"%d\"}` to the container.", tp*pp*dp),
			"The container requests no GPU (no nvidia.com/gpu limit), so vLLM will find no CUDA device.")
	case tp*pp*dp > gpuCount:
		r.add("VL010", Error, srcParallel, fmt.Sprintf("Set nvidia.com/gpu to %d, or lower the parallel sizes.", tp*pp*dp),
			"vLLM needs tensor x pipeline x data parallel = %d x %d x %d = %d GPUs, but the container requests %d.", tp, pp, dp, tp*pp*dp, gpuCount)
	case tp*pp*dp < gpuCount:
		r.add("VL010", Warning, srcParallel, fmt.Sprintf("Set --tensor-parallel-size %d, or request %d GPU(s).", gpuCount/(pp*dp), tp*pp*dp),
			"The container requests %d GPUs but vLLM uses %d (TP %d x PP %d x DP %d); %d sit idle and are still paid for.", gpuCount, tp*pp*dp, tp, pp, dp, gpuCount-tp*pp*dp)
	}
	if mig != nil && tp*pp > 1 {
		r.add("VL012", Warning, srcMIG, "Prefer whole GPUs, or one larger MIG profile with TP 1. If you keep this, check the NCCL and driver versions in the image and on the node.",
			"MIG slice %s with tensor x pipeline parallel = %d: combining MIG instances needs NCCL 2.31+ (experimental MIG support), CUDA driver 13.0+ and Multi-Node NVLink disabled; on older stacks the workers fail to connect.", mig.MIG, tp*pp)
	}

	// Attention heads must divide by TP.
	if known && m.AttentionHeads > 0 && tp > 1 && m.AttentionHeads%tp != 0 {
		r.add("VL011", Error, srcTPHeads, fmt.Sprintf("Use a tensor parallel size that divides %d: %s.", m.AttentionHeads, divisors(m.AttentionHeads)),
			"%s has %d attention heads, which can't be split across %d GPUs; vLLM refuses to start.", m.ID, m.AttentionHeads, tp)
	}

	// gpu-memory-utilization.
	util, okUtil := a.Float("gpu-memory-utilization", 0.9)
	switch {
	case !okUtil:
		util = 0.9
	case util <= 0 || util > 1:
		r.add("VL020", Error, srcEngineArgs, "Use a value between 0 and 1; 0.9 is the default.",
			"--gpu-memory-utilization %s is outside (0, 1].", a.Flags["gpu-memory-utilization"])
		util = 0.9
	case util > 0.95:
		r.add("VL020", Warning, srcMemory, "Use 0.90-0.95 unless the GPU is dedicated and you've tested the peak.",
			"--gpu-memory-utilization %.2f leaves under 5%% of GPU memory for the CUDA context and anything else on the GPU; out-of-memory errors under load are likely.", util)
	}

	// Which GPU.
	var g *gpus.GPU
	if mig != nil {
		g, r.GPUVia = mig, "MIG resource"
	} else if o.GPU != "" {
		if gg, ok := gpus.Find(o.GPU); ok {
			g, r.GPUVia = &gg, "--gpu"
		}
	} else {
		sel, where := r.w.Pod.Selectors()
		cands := gpus.FromSelectors(sel, where)
		if len(cands) > 0 {
			g, r.GPUVia = &cands[0].GPU, cands[0].Via
			if len(cands) > 1 {
				var names []string
				for _, cd := range cands {
					names = append(names, cd.GPU.Name)
				}
				r.GPUVia += fmt.Sprintf(" (could land on %s; checked against the smallest)", strings.Join(names, ", "))
			}
		}
	}
	if g == nil && gpuCount > 0 {
		r.add("VL092", Info, "", "Pass --gpu (e.g. --gpu L4), or pin the pod with nodeSelector nvidia.com/gpu.product.",
			"GPU type unknown (no GPU product label in nodeSelector or node affinity), so memory checks were skipped.")
	}
	if g != nil {
		r.GPU = g.Name
		r.gpu = g
		gpuChecks(r, m, known, *g)
	}

	if known && g != nil {
		memoryChecks(r, o, m, *g, util)
	}
	if known {
		contextLenCheck(r, m)
	}

	shmCheck(r)
	probeChecks(r)
	downloadChecks(r, m, known)
	imageChecks(r)
}

func gpuRequest(c manifest.Container) (int, *gpus.GPU) {
	for _, res := range []map[string]string{c.Resources.Limits, c.Resources.Requests} {
		for k, v := range res {
			n, _ := strconv.Atoi(v)
			if k == "nvidia.com/gpu" {
				return n, nil
			}
			if g, ok := gpus.MIG(k); ok {
				return n, &g
			}
		}
	}
	return 0, nil
}

func divisors(n int) string {
	var d []string
	for _, k := range []int{1, 2, 4, 8, 16} {
		if n%k == 0 {
			d = append(d, strconv.Itoa(k))
		}
	}
	return strings.Join(d, ", ")
}

func effectiveDtype(a vllmargs.Args, m models.Model, known bool) string {
	d := strings.ToLower(a.Flags["dtype"])
	switch d {
	case "", "auto":
		if known && strings.Contains(strings.ToLower(m.Dtype), "bfloat16") {
			return "auto-bfloat16"
		}
		return "auto"
	case "half":
		return "float16"
	}
	return d
}

func gpuChecks(r *Result, m models.Model, known bool, g gpus.GPU) {
	a := r.args
	dt := effectiveDtype(a, m, known)
	if !g.BF16() {
		switch dt {
		case "bfloat16":
			r.add("VL050", Error, srcBF16, "Use --dtype half.",
				"--dtype bfloat16 on %s (compute capability %.1f): bfloat16 needs 8.0 or newer, so vLLM refuses to start.", g.Name, g.CC)
		case "auto-bfloat16":
			r.add("VL050", Warning, srcAutoDtype, "Set --dtype half explicitly.",
				"%s ships bfloat16 weights and %s (compute capability %.1f) has no bfloat16. Recent vLLM falls back to float16 with a warning; older versions refuse to start.", m.ID, g.Name, g.CC)
		}
	}
	q := strings.ToLower(a.Flags["quantization"])
	mq := strings.ToLower(m.Quant)
	fp8 := strings.Contains(q, "fp8") || mq == "fp8" || (known && mq == "compressed-tensors" && strings.Contains(strings.ToLower(m.ID), "fp8"))
	switch {
	case fp8 && g.CC < 7.5:
		r.add("VL051", Error, srcFP8Marlin, "Use a 16-bit or AWQ/GPTQ model on this GPU, or a newer GPU.",
			"FP8 weights on %s (compute capability %.1f): vLLM's weight-only FP8 fallback (Marlin) needs 7.5 or newer.", g.Name, g.CC)
	case fp8 && !g.FP8Compute():
		r.add("VL051", Info, srcFP8Marlin, "",
			"FP8 on %s (compute capability %.1f): no FP8 tensor cores, so recent vLLM runs weight-only FP8 through Marlin (memory saving, no FP8 compute speed-up). Older vLLM releases needed 8.0.", g.Name, g.CC)
	}
	if (mq == "mxfp4" || q == "mxfp4") && g.CC < 8.0 {
		r.add("VL051", Error, srcMXFP4, "Use an Ampere (A100/A10/L4) or newer GPU.",
			"MXFP4 weights (%s) on %s (compute capability %.1f): vLLM's MXFP4 kernels need 8.0 or newer.", m.ID, g.Name, g.CC)
	}
}

func memoryChecks(r *Result, o Options, m models.Model, g gpus.GPU, util float64) {
	a := r.args
	raw := strings.ToLower(strings.TrimSpace(a.Flags["max-model-len"]))
	autoFit := raw == "auto" || raw == "-1"
	maxLen, okLen := a.Int("max-model-len", 0)
	if !okLen || maxLen < 0 {
		maxLen = 0 // auto / -1 / unresolved: size against the model default
	}
	offload, _ := a.Float("cpu-offload-gb", 0)
	kvBytes, _ := a.Int("kv-cache-memory-bytes", 0)
	in := sizing.Input{
		Model: m, GPU: g, TP: r.TP, PP: r.PP, GPUMemUtil: util, MaxModelLen: maxLen,
		Dtype: effectiveDtypeForSizing(a), Quantization: a.Flags["quantization"],
		KVCacheDtype: a.Flags["kv-cache-dtype"], CPUOffloadGiB: offload,
		KVCacheMemoryBytes: int64(kvBytes), OverheadGiB: o.OverheadGiB,
	}
	s := sizing.Estimate(in)
	r.Sizing = &s
	lenFlag := "--max-model-len"
	if !a.Has("max-model-len") {
		lenFlag = "max_model_len (not set, so the model's " + strconv.Itoa(m.MaxPositionEmbeddings) + ")"
	}

	if !s.WeightsFit {
		fix := fmt.Sprintf("Use more GPUs (tensor parallel), a quantized variant (AWQ/FP8), or a larger GPU. %s holds %.1f GiB at utilization %.2f.", g.Name, s.BudgetGiB, util)
		if t := nextTP(m, g, r.TP, r.PP, util, s); t > 0 {
			fix = fmt.Sprintf("--tensor-parallel-size %d with %d GPUs fits the weights, or use a quantized variant (AWQ/FP8).", t, t*r.PP)
		}
		r.add("VL001", Error, srcMemory, fix,
			"Weights don't fit: %.1f GiB of weights + ~%.1f GiB overhead per GPU, but vLLM may use %.1f GiB of the %s's %.1f GiB (utilization %.2f, TP %d).",
			s.WeightsGiB, s.OverheadGiB, s.BudgetGiB, g.Name, s.TotalGiB, util, r.TP)
		return
	}
	if s.NoKV || s.KVBytesPerToken == 0 || s.MaxModelLen == 0 {
		return
	}
	if autoFit {
		if s.MaxLenThatFits < s.MaxModelLen {
			r.add("VL002", Info, srcAutoFit, "",
				"--max-model-len %s: vLLM will shorten the context to what fits, about %d tokens (the model allows %d).", raw, sizing.RoundDown(s.MaxLenThatFits), s.MaxModelLen)
		}
		return
	}
	needGiB := float64(s.MaxModelLen) * float64(s.KVBytesPerToken) / sizing.GiB
	ratio := needGiB / s.KVGiB
	fixes := []string{}
	if fits := sizing.RoundDown(s.MaxLenThatFits); fits > 0 {
		fixes = append(fixes, fmt.Sprintf("--max-model-len %d (or `auto`, which fits it to memory)", fits))
	}
	if s.MinUtil <= 0.95 && s.MinUtil > util && !a.Has("kv-cache-memory-bytes") {
		fixes = append(fixes, fmt.Sprintf("--gpu-memory-utilization %.2f", roundUp2(s.MinUtil)))
	}
	if !strings.HasPrefix(strings.ToLower(a.Flags["kv-cache-dtype"]), "fp8") && g.CC >= 8.9 {
		fixes = append(fixes, "--kv-cache-dtype fp8 (halves KV memory)")
	}
	if t := nextTP(m, g, r.TP, r.PP, util, s); t > 0 {
		fixes = append(fixes, fmt.Sprintf("--tensor-parallel-size %d", t))
	}
	fix := "Any one of: " + strings.Join(fixes, "; ") + "."
	switch {
	case ratio > 1+borderlineRatio && !s.UpperBound:
		r.add("VL002", Error, srcKVCheck, fix,
			"KV cache too small: %s needs %.1f GiB of KV cache for one full-length request, but only ~%.1f GiB is left after weights (%.1f GiB holds ~%d tokens). vLLM refuses to start.",
			lenFlag, needGiB, s.KVGiB, s.KVGiB, s.KVTokens)
	case ratio > 1+borderlineRatio && s.UpperBound:
		r.add("VL002", Warning, srcKVCheck, fix,
			"KV cache may be too small: %s needs up to %.1f GiB for one full-length request and ~%.1f GiB is left. This model has sliding-window layers, so the real need is lower; check the startup log.",
			lenFlag, needGiB, s.KVGiB)
	case ratio > 1-borderlineRatio:
		r.add("VL002", Warning, srcKVCheck, fix,
			"KV cache is borderline: %s needs %.1f GiB for one full-length request and ~%.1f GiB is left. Within this estimate's margin; vLLM may refuse to start.",
			lenFlag, needGiB, s.KVGiB)
	case s.Concurrency < 2 && !s.UpperBound:
		r.add("VL003", Warning, srcMemory, "Lower --max-model-len to what your prompts need, or add GPUs, so requests don't queue.",
			"Only %.1f requests at full length (%d tokens) fit in the KV cache at once; long requests will queue.", s.Concurrency, s.MaxModelLen)
	}
}

func effectiveDtypeForSizing(a vllmargs.Args) string {
	if strings.ToLower(a.Flags["dtype"]) == "float32" {
		return "float32"
	}
	return "auto"
}

// nextTP finds the smallest larger TP (that divides the heads) where the
// weights and one full-length request fit.
func nextTP(m models.Model, g gpus.GPU, tp, pp int, util float64, cur sizing.Result) int {
	for _, t := range []int{2, 4, 8} {
		if t <= tp || m.AttentionHeads%t != 0 {
			continue
		}
		s := sizing.Estimate(sizing.Input{Model: m, GPU: g, TP: t, PP: pp, GPUMemUtil: util, MaxModelLen: cur.MaxModelLen})
		if s.KVFits || (s.NoKV && s.WeightsFit) {
			return t
		}
	}
	return 0
}

func roundUp2(f float64) float64 {
	return float64(int(f*100+0.999)) / 100
}

func contextLenCheck(r *Result, m models.Model) {
	n, ok := r.args.Int("max-model-len", 0)
	if !ok || n <= 0 || m.MaxPositionEmbeddings == 0 || n <= m.MaxPositionEmbeddings {
		return
	}
	for _, e := range r.c.Env {
		if e.Name == "VLLM_ALLOW_LONG_MAX_MODEL_LEN" && (e.Value == "1" || strings.EqualFold(e.Value, "true")) {
			return
		}
	}
	if r.args.Has("hf-overrides") || r.args.Has("rope-scaling") {
		return
	}
	r.add("VL040", Error, srcLongLen, fmt.Sprintf("Use --max-model-len %d or less, or configure RoPE scaling for longer context.", m.MaxPositionEmbeddings),
		"--max-model-len %d is longer than %s's max_position_embeddings (%d); vLLM refuses to start unless VLLM_ALLOW_LONG_MAX_MODEL_LEN=1.", n, m.ID, m.MaxPositionEmbeddings)
}

// shmCheck: with more than one GPU worker, vLLM and NCCL pass data through
// /dev/shm, which is 64 MiB in a container unless a memory-backed emptyDir
// is mounted there.
func shmCheck(r *Result) {
	if r.TP*r.PP <= 1 {
		return
	}
	for _, vm := range r.c.VolumeMounts {
		if strings.TrimSuffix(vm.MountPath, "/") != "/dev/shm" {
			continue
		}
		for _, v := range r.w.Pod.Volumes {
			if v.Name == vm.Name && v.EmptyDir != nil && v.EmptyDir.Medium == "Memory" {
				return
			}
		}
	}
	r.add("VL030", Error, srcK8s, "Add volume `{name: shm, emptyDir: {medium: Memory, sizeLimit: 2Gi}}` and mount it at /dev/shm.",
		"Tensor x pipeline parallel = %d but /dev/shm is the container default (64 MiB); multi-GPU workers fail with NCCL or bus errors.", r.TP*r.PP)
}

func probeChecks(r *Result) {
	c := r.c
	if c.ReadinessProbe == nil {
		r.add("VL061", Warning, srcProbes, "Add a readinessProbe on GET /health (port 8000 by default).",
			"No readinessProbe: the Service can send traffic before the model has loaded.")
	}
	if c.LivenessProbe == nil {
		return
	}
	if c.StartupProbe != nil {
		if b := c.StartupProbe.Budget(); b < minLoadSeconds {
			r.add("VL060", Warning, srcProbes, fmt.Sprintf("Raise startupProbe failureThreshold so it allows at least %d s; measure the real load time with kube-llm-coldstart.", minLoadSeconds),
				"startupProbe allows %d s before Kubernetes restarts the container. Model download, weight loading and CUDA graph capture often take longer, giving a restart loop.", b)
		}
		return
	}
	if b := c.LivenessProbe.Budget(); b < minLoadSeconds {
		r.add("VL060", Warning, srcProbes, fmt.Sprintf("Add a startupProbe on GET /health with periodSeconds 10 and failureThreshold %d or more; measure the real load time with kube-llm-coldstart.", minLoadSeconds/10),
			"livenessProbe with no startupProbe restarts the container after %d s. Model download, weight loading and CUDA graph capture often take longer, giving a restart loop.", b)
	}
}

func isLocalModel(id string) bool {
	return strings.HasPrefix(id, "/") || strings.HasPrefix(id, "./") || strings.Contains(id, "://")
}

func downloadChecks(r *Result, m models.Model, known bool) {
	a, c := r.args, r.c
	if a.Model == "" || isLocalModel(a.Model) {
		return
	}
	hasEnv := func(names ...string) bool {
		for _, e := range c.Env {
			for _, n := range names {
				if e.Name == n {
					return true
				}
			}
		}
		return false
	}
	if known && m.Gated && !hasEnv("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") && len(c.EnvFrom) == 0 {
		r.add("VL070", Error, srcGated, "Add env HF_TOKEN from a Secret (valueFrom.secretKeyRef), for an account that has accepted the model's licence.",
			"%s is gated on Hugging Face and the container has no HF_TOKEN, so the download fails with 401.", m.ID)
	}

	// Is the HF cache on a volume?
	cache := "/root/.cache/huggingface"
	for _, e := range c.Env {
		if e.Name == "HF_HOME" && e.Value != "" {
			cache = e.Value
		}
		if e.Name == "HF_HUB_CACHE" && e.Value != "" {
			cache = e.Value
		}
	}
	if dl, ok := a.Flags["download-dir"]; ok {
		cache = dl
	}
	persistent := false
	for _, vm := range c.VolumeMounts {
		mp := strings.TrimSuffix(vm.MountPath, "/")
		if mp != "" && (cache == mp || strings.HasPrefix(cache, mp+"/")) {
			for _, v := range r.w.Pod.Volumes {
				if v.Name == vm.Name && (v.EmptyDir == nil) {
					persistent = true
				}
			}
		}
	}
	if !persistent {
		r.add("VL071", Info, srcColdstart, fmt.Sprintf("Mount a PVC (or hostPath / image volume) at %s, or pre-load the weights to a volume and serve the local path.", cache),
			"The model is downloaded from Hugging Face into %s, which is not on a persistent volume, so every restart or new replica downloads the weights again.", cache)
	}
}

func imageChecks(r *Result) {
	img := r.c.Image
	if img == "" || strings.Contains(img, "@sha256:") {
		return
	}
	last := img[strings.LastIndex(img, "/")+1:]
	tag := ""
	if i := strings.LastIndex(last, ":"); i >= 0 {
		tag = last[i+1:]
	}
	if tag == "" || tag == "latest" || tag == "nightly" {
		t := tag
		if t == "" {
			t = "(none, so latest)"
		}
		r.add("VL080", Warning, srcEngineArgs, "Pin a version tag, e.g. vllm/vllm-openai:v0.x.y, and upgrade on purpose.",
			"Image tag %s: vLLM flags and defaults change between releases, so a restart can pull a version that behaves differently.", t)
	}
	if r.args.Has("trust-remote-code") {
		r.add("VL081", Info, srcEngineArgs, "Pin the model to a revision (--revision <commit>) and review its code.",
			"--trust-remote-code runs Python code from the model repository inside the pod.")
	}
}
