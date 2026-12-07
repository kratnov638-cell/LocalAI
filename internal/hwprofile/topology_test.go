package hwprofile

import "testing"

func TestBuildTopologyMapsGroupRelativeProcessors(t *testing.T) {
	topology := buildTopology([]groupMask{
		{group: 0, mask: 0b1011},
		{group: 1, mask: 0b1001},
	})
	if topology.AvailableLogicalCPUs != 5 {
		t.Fatalf("AvailableLogicalCPUs=%d, want 5", topology.AvailableLogicalCPUs)
	}
	if len(topology.Groups) != 2 || topology.Groups[0] != 0 || topology.Groups[1] != 1 {
		t.Fatalf("Groups=%v, want [0 1]", topology.Groups)
	}
	if len(topology.GroupCPUs) != 2 || topology.GroupCPUs[0] != 3 || topology.GroupCPUs[1] != 2 {
		t.Fatalf("GroupCPUs=%v, want [3 2]", topology.GroupCPUs)
	}
	want := []Processor{{Group: 0, Number: 0, NUMANode: -1}, {Group: 0, Number: 1, NUMANode: -1}, {Group: 0, Number: 3, NUMANode: -1}, {Group: 1, Number: 0, NUMANode: -1}, {Group: 1, Number: 3, NUMANode: -1}}
	if len(topology.CPUs) != len(want) {
		t.Fatalf("CPUs=%v, want %v", topology.CPUs, want)
	}
	for i := range want {
		if topology.CPUs[i] != want[i] {
			t.Fatalf("CPUs[%d]=%+v, want %+v", i, topology.CPUs[i], want[i])
		}
	}
}

func TestApplyNUMATopologyInterleavesWorkersAcrossNodes(t *testing.T) {
	topology := buildTopology([]groupMask{{group: 0, mask: 0b1111}})
	applyNUMATopology(&topology, func(cpu Processor) (int, bool) {
		if cpu.Number < 2 {
			return 0, true
		}
		return 1, true
	})
	if len(topology.NUMANodes) != 2 || topology.NUMANodes[0] != 0 || topology.NUMANodes[1] != 1 {
		t.Fatalf("NUMANodes=%v, want [0 1]", topology.NUMANodes)
	}
	if len(topology.NUMANodeCPUs) != 2 || topology.NUMANodeCPUs[0] != 2 || topology.NUMANodeCPUs[1] != 2 {
		t.Fatalf("NUMANodeCPUs=%v, want [2 2]", topology.NUMANodeCPUs)
	}
	want := []Processor{
		{Group: 0, Number: 0, NUMANode: 0},
		{Group: 0, Number: 1, NUMANode: 0},
		{Group: 0, Number: 2, NUMANode: 1},
		{Group: 0, Number: 3, NUMANode: 1},
	}
	for i := range want {
		if topology.CPUs[i] != want[i] {
			t.Fatalf("CPUs[%d]=%+v, want %+v", i, topology.CPUs[i], want[i])
		}
	}
	wantWorkers := []Processor{want[0], want[2], want[1], want[3]}
	for i := range wantWorkers {
		if topology.WorkerCPUs[i] != wantWorkers[i] {
			t.Fatalf("WorkerCPUs[%d]=%+v, want %+v", i, topology.WorkerCPUs[i], wantWorkers[i])
		}
	}
}

func TestApplyNUMAMemoryTopologyRequiresMemoryOnEveryNode(t *testing.T) {
	topology := buildTopology([]groupMask{{group: 0, mask: 0b1111}})
	applyNUMATopology(&topology, func(cpu Processor) (int, bool) {
		if cpu.Number < 2 {
			return 0, true
		}
		return 1, true
	})
	applyNUMAMemoryTopology(&topology, func(node int) (uint64, bool) {
		if node == 0 {
			return 4 << 30, true
		}
		return 0, true
	})
	if topology.NUMAInterleaveEnabled || !topology.NUMAWorkerAffinityEnabled || len(topology.WorkerCPUs) != 4 {
		t.Fatalf("NUMA workers should prefer the populated node without interleaving: %+v", topology)
	}
	if len(topology.NUMANodeMemory) != 2 || topology.NUMANodeMemory[1] != 0 {
		t.Fatalf("NUMA memory report is incomplete: %v", topology.NUMANodeMemory)
	}
	for i := 0; i < 2; i++ {
		if topology.WorkerCPUs[i].NUMANode != 0 {
			t.Fatalf("worker %d should be placed on the populated node first: %+v", i, topology.WorkerCPUs)
		}
	}
}

func TestApplyNUMAMemoryTopologyMatchesSingleDIMMDualXeonLayout(t *testing.T) {
	topology := buildTopology([]groupMask{
		{group: 0, mask: ^uint64(0)},
		{group: 1, mask: 0xFFFF},
	})
	applyNUMATopology(&topology, func(cpu Processor) (int, bool) {
		if cpu.Group == 0 {
			return 0, true
		}
		return 1, true
	})
	applyNUMAMemoryTopology(&topology, func(node int) (uint64, bool) {
		if node == 0 {
			return 24 << 30, true
		}
		return 0, true
	})

	if topology.AvailableLogicalCPUs != 80 || len(topology.WorkerCPUs) != 80 {
		t.Fatalf("unexpected CPU capacity: available=%d workers=%d", topology.AvailableLogicalCPUs, len(topology.WorkerCPUs))
	}
	if len(topology.NUMANodeCPUs) != 2 || topology.NUMANodeCPUs[0] != 64 || topology.NUMANodeCPUs[1] != 16 {
		t.Fatalf("NUMANodeCPUs=%v, want [64 16]", topology.NUMANodeCPUs)
	}
	if topology.NUMAInterleaveEnabled || !topology.NUMAWorkerAffinityEnabled {
		t.Fatalf("single-DIMM policy should prefer the populated node without interleaving: %+v", topology)
	}
	// The Qwen SSM pool is capped at 32 workers. All of those workers should
	// land on node 0 while it is the only node with available local memory.
	for i := 0; i < 32; i++ {
		if topology.WorkerCPUs[i].NUMANode != 0 {
			t.Fatalf("worker %d was assigned to node %d, want populated node 0", i, topology.WorkerCPUs[i].NUMANode)
		}
	}
	if topology.WorkerCPUs[64].NUMANode != 1 {
		t.Fatalf("first fallback worker=%+v, want node 1 after all node-0 CPUs", topology.WorkerCPUs[64])
	}
}

func TestApplyNUMAMemoryTopologyEnablesBalancedNodes(t *testing.T) {
	topology := buildTopology([]groupMask{{group: 0, mask: 0b1111}})
	applyNUMATopology(&topology, func(cpu Processor) (int, bool) { return int(cpu.Number / 2), true })
	applyNUMAMemoryTopology(&topology, func(int) (uint64, bool) { return 2 << 30, true })
	if !topology.NUMAInterleaveEnabled || !topology.NUMAWorkerAffinityEnabled || len(topology.WorkerCPUs) != 4 {
		t.Fatalf("NUMA interleave should enable when both nodes have memory: %+v", topology)
	}
}

func TestApplyNUMAMemoryTopologyPrefersNodeWithMuchMoreAvailableRAM(t *testing.T) {
	topology := buildTopology([]groupMask{{group: 0, mask: 0b1111}})
	applyNUMATopology(&topology, func(cpu Processor) (int, bool) {
		if cpu.Number < 2 {
			return 0, true
		}
		return 1, true
	})
	applyNUMAMemoryTopology(&topology, func(node int) (uint64, bool) {
		if node == 0 {
			return 24 << 30, true
		}
		return 300 << 20, true
	})
	if topology.NUMAInterleaveEnabled || !topology.NUMAWorkerAffinityEnabled {
		t.Fatalf("strongly uneven NUMA memory should prefer the richer node: %+v", topology)
	}
	for i := 0; i < 2; i++ {
		if topology.WorkerCPUs[i].NUMANode != 0 {
			t.Fatalf("worker %d assigned to node %d, want node 0 first", i, topology.WorkerCPUs[i].NUMANode)
		}
	}
}

func TestApplyNUMAMemoryTopologyLeavesSchedulerAloneWhenAllNodesArePressured(t *testing.T) {
	topology := buildTopology([]groupMask{{group: 0, mask: 0b1111}})
	applyNUMATopology(&topology, func(cpu Processor) (int, bool) { return int(cpu.Number / 2), true })
	applyNUMAMemoryTopology(&topology, func(int) (uint64, bool) { return 64 << 20, true })
	if topology.NUMAWorkerAffinityEnabled || topology.NUMAInterleaveEnabled || len(topology.WorkerCPUs) != 0 {
		t.Fatalf("custom NUMA affinity should be disabled when every node is under memory pressure: %+v", topology)
	}
}

func TestApplyNUMATopologyKeepsOriginalOrderWhenUnavailable(t *testing.T) {
	topology := buildTopology([]groupMask{{group: 0, mask: 0b11}})
	before := append([]Processor(nil), topology.CPUs...)
	applyNUMATopology(&topology, func(Processor) (int, bool) { return -1, false })
	if len(topology.NUMANodes) != 0 || len(topology.NUMANodeCPUs) != 0 {
		t.Fatalf("unexpected NUMA metadata: %+v", topology)
	}
	for i := range before {
		if topology.CPUs[i] != before[i] {
			t.Fatalf("CPU order changed without NUMA data: got %+v want %+v", topology.CPUs, before)
		}
	}
}

func TestApplyNUMATopologyDoesNotDropProcessorsOnPartialFailure(t *testing.T) {
	topology := buildTopology([]groupMask{{group: 0, mask: 0b111}})
	before := append([]Processor(nil), topology.CPUs...)
	applyNUMATopology(&topology, func(cpu Processor) (int, bool) {
		if cpu.Number == 1 {
			return -1, false
		}
		return int(cpu.Number), true
	})
	if len(topology.CPUs) != len(before) || len(topology.NUMANodes) != 0 {
		t.Fatalf("partial NUMA failure changed topology: %+v", topology)
	}
	for i := range before {
		if topology.CPUs[i] != before[i] {
			t.Fatalf("partial NUMA failure reordered CPUs: got %+v want %+v", topology.CPUs, before)
		}
	}
}

func TestBuildTopologyIgnoresEmptyGroups(t *testing.T) {
	topology := buildTopology([]groupMask{{group: 0, mask: 0}, {group: 2, mask: 1 << 5}})
	if topology.AvailableLogicalCPUs != 1 || len(topology.Groups) != 1 || topology.Groups[0] != 2 {
		t.Fatalf("unexpected topology for sparse groups: %+v", topology)
	}
	if topology.CPUs[0] != (Processor{Group: 2, Number: 5, NUMANode: -1}) {
		t.Fatalf("CPU=%+v, want group 2 processor 5", topology.CPUs[0])
	}
}

func TestFallbackTopologyKeepsSingleGroup(t *testing.T) {
	topology := fallbackTopology()
	if len(topology.Groups) != 1 || topology.Groups[0] != 0 {
		t.Fatalf("fallback groups=%v, want [0]", topology.Groups)
	}
	if topology.AvailableLogicalCPUs < 1 || topology.GroupCPUs[0] != topology.AvailableLogicalCPUs {
		t.Fatalf("invalid fallback topology: %+v", topology)
	}
}
