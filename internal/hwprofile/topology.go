package hwprofile

import (
	"runtime"
	"sort"
)

type groupMask struct {
	group uint16
	mask  uint64
}

// Processor identifies one logical processor using its Windows processor-group
// number and its group-relative processor number.
type Processor struct {
	Group    uint16 `json:"group"`
	Number   uint8  `json:"number"`
	NUMANode int    `json:"numa_node"`
}

// Topology contains only processors that the current process can successfully
// assign to one of its worker threads.
type Topology struct {
	Groups                    []uint16
	GroupCPUs                 []int
	NUMANodes                 []int
	NUMANodeCPUs              []int
	NUMANodeMemory            []uint64
	CPUs                      []Processor
	WorkerCPUs                []Processor
	NUMAWorkerAffinityEnabled bool
	NUMAInterleaveEnabled     bool
	AvailableLogicalCPUs      int
	AffinityProbeFailures     int
	AffinityRestoreFailures   int
}

func (t Topology) clone() Topology {
	return Topology{
		Groups:                    append([]uint16(nil), t.Groups...),
		GroupCPUs:                 append([]int(nil), t.GroupCPUs...),
		NUMANodes:                 append([]int(nil), t.NUMANodes...),
		NUMANodeCPUs:              append([]int(nil), t.NUMANodeCPUs...),
		NUMANodeMemory:            append([]uint64(nil), t.NUMANodeMemory...),
		CPUs:                      append([]Processor(nil), t.CPUs...),
		WorkerCPUs:                append([]Processor(nil), t.WorkerCPUs...),
		NUMAWorkerAffinityEnabled: t.NUMAWorkerAffinityEnabled,
		NUMAInterleaveEnabled:     t.NUMAInterleaveEnabled,
		AvailableLogicalCPUs:      t.AvailableLogicalCPUs,
		AffinityProbeFailures:     t.AffinityProbeFailures,
		AffinityRestoreFailures:   t.AffinityRestoreFailures,
	}
}

// CurrentTopology returns a snapshot of the usable logical processors.
func CurrentTopology() Topology { return platformTopology() }

// AvailableLogicalCPUs returns the number of processors verified as usable by
// this process, including processors in other Windows processor groups.
func AvailableLogicalCPUs() int { return platformAvailableLogicalCPUs() }

// Groups returns the processor-group IDs represented in the current topology.
func Groups() []uint16 { return CurrentTopology().Groups }

// GroupCPUs returns the usable logical-processor count for each group in Groups.
func GroupCPUs() []int { return CurrentTopology().GroupCPUs }

// fallbackTopology preserves the runtime's process-visible CPU count when the
// platform topology APIs are unavailable.
func fallbackTopology() Topology {
	n := runtime.NumCPU()
	if n < 1 {
		n = 1
	}
	t := Topology{Groups: []uint16{0}, GroupCPUs: []int{n}, AvailableLogicalCPUs: n}
	for i := 0; i < n && i < 64; i++ {
		t.CPUs = append(t.CPUs, Processor{Group: 0, Number: uint8(i), NUMANode: -1})
	}
	return t
}

func buildTopology(groups []groupMask) Topology {
	t := Topology{}
	for _, group := range groups {
		count := 0
		for cpu := uint8(0); cpu < 64; cpu++ {
			if group.mask&(uint64(1)<<cpu) == 0 {
				continue
			}
			t.CPUs = append(t.CPUs, Processor{Group: group.group, Number: cpu, NUMANode: -1})
			count++
		}
		if count > 0 {
			t.Groups = append(t.Groups, group.group)
			t.GroupCPUs = append(t.GroupCPUs, count)
			t.AvailableLogicalCPUs += count
		}
	}
	return t
}

// applyNUMATopology annotates processors with their NUMA node and interleaves
// the worker order across nodes. This avoids assigning all early workers to
// one node on machines whose OS processor numbering is node-contiguous.
// Missing node information leaves the original, safe processor order intact.
func applyNUMATopology(t *Topology, lookup func(Processor) (int, bool)) {
	if t == nil || lookup == nil || len(t.CPUs) == 0 {
		return
	}
	buckets := make(map[int][]Processor)
	nodes := make([]int, 0)
	for _, cpu := range t.CPUs {
		node, ok := lookup(cpu)
		if !ok || node < 0 {
			// Never drop CPUs because one topology query failed. Keep the
			// original order and let Windows schedule them normally instead.
			return
		}
		cpu.NUMANode = node
		if _, exists := buckets[node]; !exists {
			nodes = append(nodes, node)
		}
		buckets[node] = append(buckets[node], cpu)
	}
	if len(nodes) == 0 {
		return
	}
	sort.Ints(nodes)
	ordered := make([]Processor, 0, len(t.CPUs))
	maxPerNode := 0
	for _, node := range nodes {
		if len(buckets[node]) > maxPerNode {
			maxPerNode = len(buckets[node])
		}
		t.NUMANodes = append(t.NUMANodes, node)
		t.NUMANodeCPUs = append(t.NUMANodeCPUs, len(buckets[node]))
	}
	for index := 0; index < maxPerNode; index++ {
		for _, node := range nodes {
			if index < len(buckets[node]) {
				ordered = append(ordered, buckets[node][index])
			}
		}
	}
	// Keep the canonical processor list in OS order. NUMA interleaving is only
	// activated after confirming that every node has usable local memory.
	byProcessor := make(map[Processor]Processor, len(t.CPUs))
	for _, cpu := range ordered {
		byProcessor[Processor{Group: cpu.Group, Number: cpu.Number, NUMANode: -1}] = cpu
	}
	for i, cpu := range t.CPUs {
		if annotated, ok := byProcessor[Processor{Group: cpu.Group, Number: cpu.Number, NUMANode: -1}]; ok {
			t.CPUs[i] = annotated
		}
	}
	if len(nodes) > 1 {
		t.WorkerCPUs = ordered
	}
}

// applyNUMAMemoryTopology orders workers by local-memory availability. Balanced
// nodes are interleaved; on a partially populated NUMA system, workers on the
// node with more available local memory are assigned first. If every node is
// under pressure or the API is unavailable, custom NUMA affinity is disabled.
func applyNUMAMemoryTopology(t *Topology, lookup func(node int) (uint64, bool)) {
	if t == nil || lookup == nil || len(t.NUMANodes) == 0 {
		return
	}
	const minimumNodeAvailable = uint64(256 << 20)
	availableByNode := make([]uint64, 0, len(t.NUMANodes))
	allNodesReady := true
	hasUsableNode := false
	minAvailable := ^uint64(0)
	maxAvailable := uint64(0)
	for _, node := range t.NUMANodes {
		available, ok := lookup(node)
		if !ok {
			t.NUMANodeMemory = nil
			t.WorkerCPUs = nil
			return
		}
		availableByNode = append(availableByNode, available)
		if available < minAvailable {
			minAvailable = available
		}
		if available > maxAvailable {
			maxAvailable = available
		}
		if available < minimumNodeAvailable {
			allNodesReady = false
		} else {
			hasUsableNode = true
		}
	}
	t.NUMANodeMemory = availableByNode
	if !hasUsableNode {
		t.WorkerCPUs = nil
		return
	}
	if len(t.NUMANodes) < 2 {
		return
	}
	t.NUMAWorkerAffinityEnabled = true
	// A node merely clearing the minimum threshold does not make the memory
	// distribution balanced. Avoid 1:1 worker interleaving when one node has
	// less than half the available memory of the most available node.
	if allNodesReady && minAvailable >= maxAvailable/2 {
		t.NUMAInterleaveEnabled = true
		return
	}
	// When only one NUMA node has meaningful free memory (for example, a server
	// with its first DIMM installed on one NUMA node), assign early workers to
	// that node first. Remaining CPUs stay available after the local set.
	nodeOrder := append([]int(nil), t.NUMANodes...)
	availableByID := make(map[int]uint64, len(nodeOrder))
	for i, node := range nodeOrder {
		availableByID[node] = availableByNode[i]
	}
	sort.SliceStable(nodeOrder, func(i, j int) bool {
		return availableByID[nodeOrder[i]] > availableByID[nodeOrder[j]]
	})
	buckets := make(map[int][]Processor, len(nodeOrder))
	for _, cpu := range t.CPUs {
		buckets[cpu.NUMANode] = append(buckets[cpu.NUMANode], cpu)
	}
	ordered := make([]Processor, 0, len(t.CPUs))
	for _, node := range nodeOrder {
		ordered = append(ordered, buckets[node]...)
	}
	t.WorkerCPUs = ordered
}

// PinWorker pins the calling goroutine to a stable OS thread and assigns that
// thread to the workerIndex-th usable processor. The returned function restores
// the prior affinity and unlocks the OS thread. Unsupported platforms return a
// no-op function.
func PinWorker(workerIndex int) func() { return platformPinWorker(workerIndex) }
