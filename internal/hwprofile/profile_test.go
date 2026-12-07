package hwprofile

import (
	"runtime"
	"testing"
)

func TestWorkerLimitNeverExceedsProcessCapacity(t *testing.T) {
	t.Setenv("LOCALAI_CPU_THREADS", "999")
	want := min(runtime.GOMAXPROCS(0), CurrentTopology().AvailableLogicalCPUs)
	if want < 1 {
		want = runtime.GOMAXPROCS(0)
	}
	if got := WorkerLimit(); got != want {
		t.Fatalf("WorkerLimit()=%d, want verified process limit %d", got, want)
	}
}

func TestAvailableLogicalCPUsMatchesTopologySnapshot(t *testing.T) {
	want := CurrentTopology().AvailableLogicalCPUs
	if got := AvailableLogicalCPUs(); got != want {
		t.Fatalf("AvailableLogicalCPUs()=%d, want topology snapshot %d", got, want)
	}
}

func TestWorkerLimitHonoursSmallerOverride(t *testing.T) {
	t.Setenv("LOCALAI_CPU_THREADS", "2")
	want := min(2, runtime.GOMAXPROCS(0))
	if got := WorkerLimit(); got != want {
		t.Fatalf("WorkerLimit()=%d, want %d", got, want)
	}
}

func TestWorkerLimitIgnoresInvalidOverride(t *testing.T) {
	t.Setenv("LOCALAI_CPU_THREADS", "not-a-number")
	if got, want := WorkerLimit(), runtime.GOMAXPROCS(0); got != want {
		t.Fatalf("WorkerLimit()=%d, want default %d", got, want)
	}
}

func TestWorkerLimitIsClampedToVerifiedTopology(t *testing.T) {
	for _, tc := range []struct {
		name      string
		maxProcs  int
		available int
		override  string
		want      int
	}{
		{name: "topology below gomaxprocs", maxProcs: 32, available: 6, want: 6},
		{name: "override below topology", maxProcs: 32, available: 12, override: "4", want: 4},
		{name: "override above topology", maxProcs: 32, available: 12, override: "64", want: 12},
		{name: "gomaxprocs below topology", maxProcs: 4, available: 12, want: 4},
		{name: "fallback unknown topology", maxProcs: 8, available: 0, want: 8},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := workerLimitFor(tc.maxProcs, tc.available, tc.override); got != tc.want {
				t.Fatalf("workerLimitFor(%d,%d,%q)=%d, want %d", tc.maxProcs, tc.available, tc.override, got, tc.want)
			}
		})
	}
}

func TestNativeCompatibilityRequiresAllFeatures(t *testing.T) {
	base := Profile{OperatingSystem: "windows", Architecture: "amd64", AVX: true, AVX2: true, FMA: true}
	if !base.NativeCompatible() {
		t.Fatal("complete AVX2/FMA profile should be compatible")
	}
	for _, mutate := range []func(*Profile){
		func(p *Profile) { p.AVX = false },
		func(p *Profile) { p.AVX2 = false },
		func(p *Profile) { p.FMA = false },
		func(p *Profile) { p.Architecture = "arm64" },
		func(p *Profile) { p.OperatingSystem = "linux" },
	} {
		p := base
		mutate(&p)
		if p.NativeCompatible() {
			t.Fatalf("profile %+v incorrectly accepted", p)
		}
	}
}

func TestRecommendedCachesAreBounded(t *testing.T) {
	packed := RecommendedPackedCacheBytes()
	expert := RecommendedExpertCacheBytes()
	if packed < 256<<20 || packed > 8<<30 {
		t.Fatalf("packed cache outside safety bounds: %d", packed)
	}
	if expert < 128<<20 || expert > 8<<30 {
		t.Fatalf("expert cache outside safety bounds: %d", expert)
	}
}

func TestExpertCacheBudgetOverride(t *testing.T) {
	t.Setenv("LOCALAI_EXPERT_CACHE_GB", "2")
	if got, want := RecommendedExpertCacheBytes(), uint64(2<<30); got != want {
		t.Fatalf("expert cache override=%d, want %d", got, want)
	}
	t.Setenv("LOCALAI_EXPERT_CACHE_GB", "0")
	if got := RecommendedExpertCacheBytes(); got != 0 {
		t.Fatalf("zero expert cache override=%d, want 0", got)
	}
}
