package manifest

import (
	"strings"
	"testing"
)

func TestParseKinds(t *testing.T) {
	y := `
# Source: chart/templates/svc.yaml
apiVersion: v1
kind: Service
metadata: {name: s}
---
apiVersion: batch/v1
kind: CronJob
metadata: {name: cj, namespace: ns}
spec:
  jobTemplate:
    spec:
      template:
        spec:
          containers: [{name: a, image: x, command: "vllm serve m"}]
---
apiVersion: v1
kind: List
items:
  - apiVersion: v1
    kind: Pod
    metadata: {name: p}
    spec:
      containers: [{name: b, image: y, args: [m]}]
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
              - matchExpressions:
                  - {key: nvidia.com/gpu.product, operator: In, values: [NVIDIA-L4]}
                  - {key: other, operator: NotIn, values: [z]}
`
	ws, err := Parse([]byte(y), "f.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if len(ws) != 2 {
		t.Fatalf("%d workloads", len(ws))
	}
	if ws[0].Ref() != "CronJob/ns/cj" || ws[0].Pod.Containers[0].Command[0] != "vllm serve m" {
		t.Errorf("cronjob: %+v", ws[0])
	}
	sel, where := ws[1].Pod.Selectors()
	if sel["nvidia.com/gpu.product"][0] != "NVIDIA-L4" || where["nvidia.com/gpu.product"] != "nodeAffinity" || len(sel["other"]) != 0 {
		t.Errorf("selectors %v %v", sel, where)
	}
}

func TestReadStdinJSON(t *testing.T) {
	j := `{"apiVersion":"v1","kind":"Pod","metadata":{"name":"p"},"spec":{"containers":[{"name":"c","image":"i"}]}}`
	ws, err := ReadPaths([]string{"-"}, strings.NewReader(j))
	if err != nil || len(ws) != 1 || ws[0].File != "<stdin>" {
		t.Fatalf("%v %+v", err, ws)
	}
}

func TestProbeBudget(t *testing.T) {
	if b := (Probe{}).Budget(); b != 30 {
		t.Errorf("default budget %d", b)
	}
	if b := (Probe{InitialDelaySeconds: 60, PeriodSeconds: 5, FailureThreshold: 10}).Budget(); b != 110 {
		t.Errorf("budget %d", b)
	}
}
