package gguf

import "testing"

func TestNativeDLLWorkerPolicyVersions(t *testing.T) {
	tests := []struct {
		version string
		want    bool
	}{
		{"v5", false},
		{"v6", true},
		{"v7", true},
		{"unavailable", false},
	}
	for _, tt := range tests {
		t.Run(tt.version, func(t *testing.T) {
			if got := nativeDLLUsesScalableWorkerPolicy(tt.version); got != tt.want {
				t.Fatalf("nativeDLLUsesScalableWorkerPolicy(%q)=%t, want %t", tt.version, got, tt.want)
			}
		})
	}
}

func TestDefaultNativeWorkerPolicyUsesMeasuredQuantAndShape(t *testing.T) {
	tests := []struct {
		name string
		rows uint64
		typ  uint32
		want int
	}{
		{"zaya-large-q6k-head", 248320, 14, 6},
		{"qwen-large-q4k-head", 248320, 12, 8},
		{"qwen-ffn-gate-q4k", 4096, 12, 8},
		{"q8-matrix", 16384, 8, 6},
		{"small-q4-0", 1024, 2, 4},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := defaultNativeWorkers(tt.rows, tt.typ); got != tt.want {
				t.Fatalf("defaultNativeWorkers(%d,%d)=%d, want %d", tt.rows, tt.typ, got, tt.want)
			}
		})
	}
}

func TestSelectNativeWorkersScalesAndHonoursExplicitRequests(t *testing.T) {
	tests := []struct {
		name      string
		rows      uint64
		typ       uint32
		requested int
		capacity  int
		want      int
	}{
		{"small-machine-q6k", 248320, 14, 0, 8, 6},
		{"small-machine-q4k", 248320, 12, 0, 8, 8},
		{"8-thread-q4k-ffn-uses-seven", 12288, 12, 0, 8, 7},
		{"8-thread-q5k-projection-uses-seven", 8192, 13, 0, 8, 7},
		{"q4k-row-before-threshold", 4095, 12, 0, 8, 6},
		{"q4k-row-at-threshold", 4096, 12, 0, 8, 7},
		{"q4k-row-before-large-matrix", 65535, 12, 0, 8, 7},
		{"q4k-large-matrix-keeps-eight", 65536, 12, 0, 8, 8},
		{"q5k-capacity-seven", 8192, 13, 0, 7, 7},
		{"q5k-capacity-six-is-capped", 8192, 13, 0, 6, 6},
		{"large-server-default-scales", 248320, 14, 0, 32, 32},
		{"large-server-small-ffn-does-not-fan-out", 4096, 12, 0, 32, 8},
		{"large-server-router-stays-small", 128, 2, 0, 32, 4},
		{"explicit-request-preserved", 248320, 12, 4, 32, 4},
		{"explicit-request-capped", 248320, 12, 16, 8, 8},
		{"zero-capacity-falls-back-safely", 248320, 12, 0, 0, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := selectNativeWorkers(tt.rows, tt.typ, tt.requested, tt.capacity); got != tt.want {
				t.Fatalf("selectNativeWorkers()=%d, want %d", got, tt.want)
			}
		})
	}
}

func TestNativeBatchWorkerPolicyAvoidsUnboundedFanoutOnSmallProjections(t *testing.T) {
	tests := []struct {
		name      string
		rows      uint64
		typ       uint32
		requested int
		capacity  int
		want      int
	}{
		{"dual-xeon-small-prefill-projection", 4096, 12, 0, 80, 8},
		{"dual-xeon-router-projection", 128, 2, 0, 80, 4},
		{"dual-xeon-large-output-matrix", 248320, 12, 0, 80, 80},
		{"dual-xeon-explicit-16", 4096, 12, 16, 80, 16},
		{"8-thread-workstation-q4k-ffn", 4096, 12, 0, 8, 7},
		{"8-thread-workstation-q5k", 8192, 13, 0, 8, 7},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := selectNativeWorkers(tt.rows, tt.typ, tt.requested, tt.capacity); got != tt.want {
				t.Fatalf("batch worker policy=%d, want %d", got, tt.want)
			}
		})
	}
}
