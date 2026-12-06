package gpus

import "testing"

func TestFind(t *testing.T) {
	for in, want := range map[string]string{
		"L4": "L4", "l40s": "L40S", "NVIDIA-L4": "L4", "NVIDIA-L40S": "L40S", "NVIDIA-L40": "L40",
		"NVIDIA-A10G": "A10G", "NVIDIA-A100-SXM4-80GB": "A100-80GB", "NVIDIA-A100-SXM4-40GB": "A100-40GB",
		"NVIDIA-A100-80GB-PCIe": "A100-80GB", "Tesla-T4": "T4", "NVIDIA-H100-80GB-HBM3": "H100-80GB",
		"NVIDIA-H100-NVL": "H100-NVL", "NVIDIA-H200": "H200", "nvidia-tesla-a100": "A100-40GB",
		"nvidia-a100-80gb": "A100-80GB", "nvidia-h100-mega-80gb": "H100-80GB", "nvidia-l4": "L4",
		"NVIDIA-GeForce-RTX-4090": "RTX-4090", "Tesla-V100-SXM2-32GB": "V100-32GB",
	} {
		g, ok := Find(in)
		if !ok || g.Name != want {
			t.Errorf("Find(%q) = %q, want %q", in, g.Name, want)
		}
	}
	if _, ok := Find("MI300X"); ok {
		t.Error("AMD GPU matched")
	}
}

func TestFromSelectors(t *testing.T) {
	c := FromSelectors(map[string][]string{"node.kubernetes.io/instance-type": {"g6.12xlarge"}}, map[string]string{"node.kubernetes.io/instance-type": "nodeSelector"})
	if len(c) != 1 || c[0].GPU.Name != "L4" {
		t.Fatalf("g6 = %+v", c)
	}
	c = FromSelectors(map[string][]string{"nvidia.com/gpu.product": {"NVIDIA-A100-SXM4-80GB", "NVIDIA-L4"}}, map[string]string{})
	if len(c) != 2 || c[0].GPU.Name != "L4" {
		t.Fatalf("smallest first: %+v", c)
	}
	c = FromSelectors(map[string][]string{"node.kubernetes.io/instance-type": {"a2-ultragpu-1g"}}, map[string]string{})
	if len(c) != 1 || c[0].GPU.Name != "A100-80GB" {
		t.Fatalf("a2-ultragpu = %+v", c)
	}
}

func TestMIG(t *testing.T) {
	g, ok := MIG("nvidia.com/mig-3g.40gb")
	if !ok || g.MIG != "3g.40gb" || g.MemGiB() < 37 || g.MemGiB() > 40 {
		t.Fatalf("MIG = %+v", g)
	}
	if _, ok := MIG("nvidia.com/gpu"); ok {
		t.Error("whole GPU parsed as MIG")
	}
}
