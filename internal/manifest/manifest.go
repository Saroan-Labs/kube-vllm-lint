// Package manifest reads Kubernetes YAML (files, directories, stdin, helm
// template or kustomize output) and returns the pod templates in it.
package manifest

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"go.yaml.in/yaml/v3"
)

// Workload is one object with a pod template.
type Workload struct {
	Kind      string
	Name      string
	Namespace string
	File      string
	Line      int
	Pod       PodSpec
}

// Ref is "Deployment/ns/name (file:line)".
func (w Workload) Ref() string {
	ns := w.Namespace
	if ns != "" {
		ns += "/"
	}
	return fmt.Sprintf("%s/%s%s", w.Kind, ns, w.Name)
}

// PodSpec is the subset of a pod spec the linter reads.
type PodSpec struct {
	NodeSelector   map[string]string `yaml:"nodeSelector"`
	Affinity       *Affinity         `yaml:"affinity"`
	Containers     []Container       `yaml:"containers"`
	Volumes        []Volume          `yaml:"volumes"`
	ResourceClaims []yaml.Node       `yaml:"resourceClaims"`
}

type Affinity struct {
	NodeAffinity *struct {
		Required *struct {
			Terms []struct {
				Exprs []struct {
					Key      string   `yaml:"key"`
					Operator string   `yaml:"operator"`
					Values   []string `yaml:"values"`
				} `yaml:"matchExpressions"`
			} `yaml:"nodeSelectorTerms"`
		} `yaml:"requiredDuringSchedulingIgnoredDuringExecution"`
	} `yaml:"nodeAffinity"`
}

type Container struct {
	Name         string      `yaml:"name"`
	Image        string      `yaml:"image"`
	Command      []string    `yaml:"-"`
	Args         []string    `yaml:"-"`
	Env          []EnvVar    `yaml:"env"`
	EnvFrom      []yaml.Node `yaml:"envFrom"`
	Resources    Resources   `yaml:"resources"`
	VolumeMounts []struct {
		Name      string `yaml:"name"`
		MountPath string `yaml:"mountPath"`
	} `yaml:"volumeMounts"`
	LivenessProbe  *Probe `yaml:"livenessProbe"`
	ReadinessProbe *Probe `yaml:"readinessProbe"`
	StartupProbe   *Probe `yaml:"startupProbe"`
}

// UnmarshalYAML accepts command/args as lists (normal) or a single string.
func (c *Container) UnmarshalYAML(n *yaml.Node) error {
	type plain Container
	var raw struct {
		plain   `yaml:",inline"`
		Command yaml.Node `yaml:"command"`
		Args    yaml.Node `yaml:"args"`
	}
	if err := n.Decode(&raw); err != nil {
		return err
	}
	*c = Container(raw.plain)
	var err error
	if c.Command, err = strList(&raw.Command); err != nil {
		return err
	}
	c.Args, err = strList(&raw.Args)
	return err
}

func strList(n *yaml.Node) ([]string, error) {
	switch n.Kind {
	case 0:
		return nil, nil
	case yaml.ScalarNode:
		return []string{n.Value}, nil
	}
	var out []string
	err := n.Decode(&out)
	return out, err
}

type EnvVar struct {
	Name      string     `yaml:"name"`
	Value     string     `yaml:"value"`
	ValueFrom *yaml.Node `yaml:"valueFrom"`
}

type Resources struct {
	Limits   map[string]string `yaml:"limits"`
	Requests map[string]string `yaml:"requests"`
	Claims   []yaml.Node       `yaml:"claims"`
}

type Probe struct {
	InitialDelaySeconds int        `yaml:"initialDelaySeconds"`
	PeriodSeconds       int        `yaml:"periodSeconds"`
	FailureThreshold    int        `yaml:"failureThreshold"`
	HTTPGet             *yaml.Node `yaml:"httpGet"`
}

// Budget is how long the probe tolerates failure before acting: the
// initial delay plus period x failureThreshold, with Kubernetes defaults.
func (p Probe) Budget() int {
	period, fail := p.PeriodSeconds, p.FailureThreshold
	if period == 0 {
		period = 10
	}
	if fail == 0 {
		fail = 3
	}
	return p.InitialDelaySeconds + period*fail
}

type Volume struct {
	Name     string `yaml:"name"`
	EmptyDir *struct {
		Medium    string `yaml:"medium"`
		SizeLimit string `yaml:"sizeLimit"`
	} `yaml:"emptyDir"`
	PersistentVolumeClaim *yaml.Node `yaml:"persistentVolumeClaim"`
	HostPath              *yaml.Node `yaml:"hostPath"`
	Image                 *yaml.Node `yaml:"image"`
	CSI                   *yaml.Node `yaml:"csi"`
	Ephemeral             *yaml.Node `yaml:"ephemeral"`
	NFS                   *yaml.Node `yaml:"nfs"`
}

// Selectors returns the node label values a pod requires, from nodeSelector
// and required node affinity (In / single-value). where says which.
func (p PodSpec) Selectors() (map[string][]string, map[string]string) {
	sel := map[string][]string{}
	where := map[string]string{}
	for k, v := range p.NodeSelector {
		sel[k] = append(sel[k], v)
		where[k] = "nodeSelector"
	}
	if p.Affinity != nil && p.Affinity.NodeAffinity != nil && p.Affinity.NodeAffinity.Required != nil {
		for _, t := range p.Affinity.NodeAffinity.Required.Terms {
			for _, e := range t.Exprs {
				if e.Operator == "In" {
					sel[e.Key] = append(sel[e.Key], e.Values...)
					if where[e.Key] == "" {
						where[e.Key] = "nodeAffinity"
					}
				}
			}
		}
	}
	return sel, where
}

// templatePath is where the pod spec lives for each kind.
var templatePath = map[string][]string{
	"Pod":         {"spec"},
	"Deployment":  {"spec", "template", "spec"},
	"StatefulSet": {"spec", "template", "spec"},
	"DaemonSet":   {"spec", "template", "spec"},
	"ReplicaSet":  {"spec", "template", "spec"},
	"Job":         {"spec", "template", "spec"},
	"CronJob":     {"spec", "jobTemplate", "spec", "template", "spec"},
}

// ReadPaths reads files and directories (*.yaml, *.yml, *.json,
// recursively). "-" reads stdin.
func ReadPaths(paths []string, stdin io.Reader) ([]Workload, error) {
	var out []Workload
	for _, p := range paths {
		if p == "-" {
			b, err := io.ReadAll(stdin)
			if err != nil {
				return nil, err
			}
			ws, err := Parse(b, "<stdin>")
			if err != nil {
				return nil, err
			}
			out = append(out, ws...)
			continue
		}
		var files []string
		err := filepath.WalkDir(p, func(f string, d os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				if f != p && strings.HasPrefix(d.Name(), ".") {
					return filepath.SkipDir
				}
				return nil
			}
			ext := strings.ToLower(filepath.Ext(f))
			if f == p || ext == ".yaml" || ext == ".yml" || ext == ".json" {
				files = append(files, f)
			}
			return nil
		})
		if err != nil {
			return nil, err
		}
		sort.Strings(files)
		for _, f := range files {
			b, err := os.ReadFile(f)
			if err != nil {
				return nil, err
			}
			ws, err := Parse(b, f)
			if err != nil {
				return nil, err
			}
			out = append(out, ws...)
		}
	}
	return out, nil
}

// Parse reads every YAML document in b (JSON is YAML too).
func Parse(b []byte, file string) ([]Workload, error) {
	dec := yaml.NewDecoder(bytes.NewReader(b))
	var out []Workload
	for {
		var doc yaml.Node
		err := dec.Decode(&doc)
		if errors.Is(err, io.EOF) {
			return out, nil
		}
		if err != nil {
			return nil, fmt.Errorf("%s: %w", file, err)
		}
		if len(doc.Content) == 0 {
			continue
		}
		ws, err := fromObject(doc.Content[0], file)
		if err != nil {
			return nil, err
		}
		out = append(out, ws...)
	}
}

func fromObject(n *yaml.Node, file string) ([]Workload, error) {
	if n.Kind != yaml.MappingNode {
		return nil, nil
	}
	kind := scalar(get(n, "kind"))
	if kind == "List" || strings.HasSuffix(kind, "List") {
		var out []Workload
		if items := get(n, "items"); items != nil {
			for _, it := range items.Content {
				ws, err := fromObject(it, file)
				if err != nil {
					return nil, err
				}
				out = append(out, ws...)
			}
		}
		return out, nil
	}
	path, ok := templatePath[kind]
	if !ok {
		return nil, nil
	}
	spec := n
	for _, k := range path {
		if spec = get(spec, k); spec == nil {
			return nil, nil
		}
	}
	w := Workload{Kind: kind, File: file, Line: n.Line}
	if md := get(n, "metadata"); md != nil {
		w.Name = scalar(get(md, "name"))
		w.Namespace = scalar(get(md, "namespace"))
	}
	if err := spec.Decode(&w.Pod); err != nil {
		return nil, fmt.Errorf("%s:%d %s/%s: %w", file, n.Line, kind, w.Name, err)
	}
	return []Workload{w}, nil
}

func get(n *yaml.Node, key string) *yaml.Node {
	if n == nil || n.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(n.Content); i += 2 {
		if n.Content[i].Value == key {
			return n.Content[i+1]
		}
	}
	return nil
}

func scalar(n *yaml.Node) string {
	if n == nil {
		return ""
	}
	return n.Value
}
