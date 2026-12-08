// Package hwprofile detects the resources available to this LocalAI process.
// It deliberately reports process-visible CPUs rather than the host's socket
// or core count: Windows affinity and processor-group limits can hide CPUs.
package hwprofile

import (
	"fmt"
	"os"
	"runtime"
	"strconv"

	"golang.org/x/sys/cpu"
)

type Profile struct {
	OperatingSystem           string   `json:"operating_system"`
	Architecture              string   `json:"architecture"`
	LogicalCPUs               int      `json:"logical_cpus"`
	AvailableLogicalCPUs      int      `json:"available_logical_cpus"`
	Groups                    []uint16 `json:"processor_groups"`
	GroupCPUs                 []int    `json:"group_cpus"`
	NUMANodes                 []int    `json:"numa_nodes"`
	NUMANodeCPUs              []int    `json:"numa_node_cpus"`
	NUMANodeMemory            []uint64 `json:"numa_node_available_memory_bytes"`
	NUMAWorkerAffinityEnabled bool     `json:"numa_worker_affinity_enabled"`
	NUMAInterleaveEnabled     bool     `json:"numa_interleave_enabled"`
	AffinityProbeFailures     int      `json:"affinity_probe_failures"`
	AffinityRestoreFailures   int      `json:"affinity_restore_failures"`
	GoMaxProcs                int      `json:"go_max_procs"`
	AVX                       bool     `json:"avx"`
	AVX2                      bool     `json:"avx2"`
	FMA                       bool     `json:"fma"`
	SSE42                     bool     `json:"sse42"`
	TotalRAM                  uint64   `json:"total_ram_bytes"`
	AvailableRAM              uint64   `json:"available_ram_bytes"`
	WorkerLimit               int      `json:"worker_limit"`
}

// Current returns capabilities visible to the running process. x/sys/cpu
// checks OSXSAVE/XCR0 as well as CPUID before exposing AVX/AVX2 flags.
func Current() Profile {
	topology := CurrentTopology()
	logical := topology.AvailableLogicalCPUs
	maxProcs := runtime.GOMAXPROCS(0)
	if logical < 1 {
		logical = 1
	}
	if maxProcs < 1 {
		maxProcs = 1
	}
	workers := WorkerLimit()
	total, available := memoryStatus()
	return Profile{
		Architecture:              runtime.GOARCH,
		OperatingSystem:           runtime.GOOS,
		LogicalCPUs:               logical,
		AvailableLogicalCPUs:      topology.AvailableLogicalCPUs,
		Groups:                    append([]uint16(nil), topology.Groups...),
		GroupCPUs:                 append([]int(nil), topology.GroupCPUs...),
		NUMANodes:                 append([]int(nil), topology.NUMANodes...),
		NUMANodeCPUs:              append([]int(nil), topology.NUMANodeCPUs...),
		NUMANodeMemory:            append([]uint64(nil), topology.NUMANodeMemory...),
		NUMAWorkerAffinityEnabled: topology.NUMAWorkerAffinityEnabled,
		NUMAInterleaveEnabled:     topology.NUMAInterleaveEnabled,
		AffinityProbeFailures:     topology.AffinityProbeFailures,
		AffinityRestoreFailures:   topology.AffinityRestoreFailures,
		GoMaxProcs:                maxProcs,
		AVX:                       cpu.X86.HasAVX,
		AVX2:                      cpu.X86.HasAVX2,
		FMA:                       cpu.X86.HasFMA,
		SSE42:                     cpu.X86.HasSSE42,
		TotalRAM:                  total,
		AvailableRAM:              available,
		WorkerLimit:               workers,
	}
}

// CPUThreadsOverride returns the parsed positive LOCALAI_CPU_THREADS override
// (or 0 if unset/invalid) and whether a non-empty environment value is present,
// without heap allocations on Windows.
func CPUThreadsOverride() (n int, set bool) {
	return platformCPUThreadsOverride()
}

// WorkerLimit honours a user override but never exceeds the process CPU quota.
func WorkerLimit() int {
	// Evaluate topology before GOMAXPROCS so multi-group Windows initialization
	// raises GOMAXPROCS to the verified logical CPU count before we read it.
	available := platformAvailableLogicalCPUs()
	maxProcs := runtime.GOMAXPROCS(0)
	override, _ := platformCPUThreadsOverride()
	return workerLimitWithOverride(maxProcs, available, override)
}

func workerLimitFor(maxProcs, available int, override string) int {
	parsed := 0
	if override != "" {
		if n, err := strconv.Atoi(override); err == nil && n > 0 {
			parsed = n
		}
	}
	return workerLimitWithOverride(maxProcs, available, parsed)
}

func workerLimitWithOverride(maxProcs, available, override int) int {
	if maxProcs < 1 {
		maxProcs = 1
	}
	if available < 1 {
		available = maxProcs
	}
	capacity := min(maxProcs, available)
	workers := capacity
	if override > 0 {
		workers = override
	}
	if workers > capacity {
		workers = capacity
	}
	if workers < 1 {
		return 1
	}
	return workers
}

// NativeCompatible reports whether the CPU and OS support the native AVX2/FMA kernels.
func (p Profile) NativeCompatible() bool {
	return p.OperatingSystem == "windows" && p.Architecture == "amd64" && p.AVX && p.AVX2 && p.FMA
}

// RecommendedPackedCacheBytes reserves most available RAM for the model,
// activations and the OS. The old fixed 8 GiB default was unsafe on smaller PCs.
func RecommendedPackedCacheBytes() uint64 {
	_, available := memoryStatus()
	if available == 0 {
		return 2 << 30
	}
	budget := available / 3
	const minBudget = uint64(256 << 20)
	const maxBudget = uint64(8 << 30)
	if budget < minBudget {
		budget = minBudget
	}
	if budget > maxBudget {
		budget = maxBudget
	}
	return budget
}

// RecommendedExpertCacheBytes gives MoE expert weights enough room to retain
// the active expert working set across several decode tokens. The budget is
// bounded by currently available RAM and can be overridden explicitly.
func RecommendedExpertCacheBytes() uint64 {
	if raw := os.Getenv("LOCALAI_EXPERT_CACHE_GB"); raw != "" {
		if n, err := strconv.ParseUint(raw, 10, 8); err == nil {
			return n * (1 << 30)
		}
	}
	_, available := memoryStatus()
	if available == 0 {
		return 1 << 30
	}
	budget := available / 4
	const minBudget = uint64(128 << 20)
	const maxBudget = uint64(8 << 30)
	if budget < minBudget {
		budget = minBudget
	}
	if budget > maxBudget {
		budget = maxBudget
	}
	return budget
}

func (p Profile) String() string {
	return fmt.Sprintf("os=%s arch=%s logical_cpus=%d groups=%v group_cpus=%v numa_nodes=%v numa_node_cpus=%v numa_node_available=%v numa_worker_affinity=%t numa_interleave=%t affinity_probe_failures=%d affinity_restore_failures=%d GOMAXPROCS=%d workers=%d AVX=%t AVX2=%t FMA=%t SSE4.2=%t RAM=%.1fGiB available=%.1fGiB",
		p.OperatingSystem, p.Architecture, p.LogicalCPUs, p.Groups, p.GroupCPUs, p.NUMANodes, p.NUMANodeCPUs, p.NUMANodeMemory, p.NUMAWorkerAffinityEnabled, p.NUMAInterleaveEnabled, p.AffinityProbeFailures, p.AffinityRestoreFailures, p.GoMaxProcs, p.WorkerLimit, p.AVX, p.AVX2, p.FMA, p.SSE42,
		float64(p.TotalRAM)/(1<<30), float64(p.AvailableRAM)/(1<<30))
}
