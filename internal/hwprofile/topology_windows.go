//go:build windows && amd64

package hwprofile

import (
	"encoding/binary"
	"os"
	"runtime"
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

const relationGroup = 4

type groupAffinity struct {
	Mask     uintptr
	Group    uint16
	Reserved [3]uint16
}

type processorNumber struct {
	Group    uint16
	Number   uint8
	Reserved uint8
}

var (
	topologyOnce sync.Once
	topology     Topology

	kernel32                         = syscall.NewLazyDLL("kernel32.dll")
	getLogicalProcessorInformationEx = kernel32.NewProc("GetLogicalProcessorInformationEx")
	getThreadGroupAffinity           = kernel32.NewProc("GetThreadGroupAffinity")
	setThreadGroupAffinity           = kernel32.NewProc("SetThreadGroupAffinity")
	getProcessAffinityMask           = kernel32.NewProc("GetProcessAffinityMask")
	getNumaProcessorNodeEx           = kernel32.NewProc("GetNumaProcessorNodeEx")
	getNumaAvailableMemoryNode       = kernel32.NewProc("GetNumaAvailableMemoryNode")
)

func platformTopology() Topology {
	topologyOnce.Do(initializeTopology)
	return topology.clone()
}

// platformAvailableLogicalCPUs returns the cached scalar capacity without
// cloning the topology slices. WorkerLimit is called on every native kernel
// invocation, so copying Groups/GroupCPUs/CPUs there creates avoidable churn.
func platformAvailableLogicalCPUs() int {
	topologyOnce.Do(initializeTopology)
	return topology.AvailableLogicalCPUs
}

func initializeTopology() {
	groups, ok := readGroupMasks()
	if !ok || len(groups) == 0 {
		topology = fallbackTopology()
		return
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	thread := windows.CurrentThread()
	var original groupAffinity
	ret, _, _ := getThreadGroupAffinity.Call(uintptr(thread), uintptr(unsafe.Pointer(&original)))
	if ret == 0 {
		topology = fallbackTopology()
		return
	}
	defer setThreadAffinity(thread, original)

	var processMask, systemMask uintptr
	ret, _, _ = getProcessAffinityMask.Call(uintptr(windows.CurrentProcess()), uintptr(unsafe.Pointer(&processMask)), uintptr(unsafe.Pointer(&systemMask)))
	if ret == 0 || processMask == 0 {
		processMask = original.Mask
	}

	usable := make([]groupMask, 0, len(groups))
	probeFailures, restoreFailures := 0, 0
	for _, group := range groups {
		mask := group.mask
		if group.group == original.Group {
			mask &= uint64(processMask)
		}
		var accepted uint64
		for cpu := uint8(0); cpu < 64; cpu++ {
			bit := uint64(1) << cpu
			if mask&bit == 0 {
				continue
			}
			if group.group == original.Group && len(groups) == 1 {
				accepted |= bit
				continue
			}
			requested := groupAffinity{Mask: uintptr(bit), Group: group.group}
			var previous groupAffinity
			setRet, _, _ := setThreadGroupAffinity.Call(uintptr(thread), uintptr(unsafe.Pointer(&requested)), uintptr(unsafe.Pointer(&previous)))
			if setRet == 0 {
				probeFailures++
				continue
			}
			accepted |= bit
			// Restore after every probe so the next candidate starts from the
			// original thread affinity, including when crossing processor groups.
			if !setThreadAffinity(thread, previous) {
				restoreFailures++
				if !setThreadAffinity(thread, original) {
					restoreFailures++
				}
				topology = fallbackTopology()
				topology.AffinityProbeFailures = probeFailures
				topology.AffinityRestoreFailures = restoreFailures
				return
			}
		}
		if accepted != 0 {
			usable = append(usable, groupMask{group: group.group, mask: accepted})
		}
	}

	topology = buildTopology(usable)
	applyNUMATopology(&topology, numaNodeForProcessor)
	applyNUMAMemoryTopology(&topology, numaAvailableMemoryForNode)
	topology.AffinityProbeFailures = probeFailures
	topology.AffinityRestoreFailures = restoreFailures
	if topology.AvailableLogicalCPUs == 0 {
		topology = fallbackTopology()
		topology.AffinityProbeFailures = probeFailures
		topology.AffinityRestoreFailures = restoreFailures
		return
	}
	if !setThreadAffinity(thread, original) {
		topology.AffinityRestoreFailures++
		topology = fallbackTopology()
		topology.AffinityProbeFailures = probeFailures
		topology.AffinityRestoreFailures = restoreFailures + 1
		return
	}
	if len(topology.Groups) > 1 && topology.AvailableLogicalCPUs > runtime.NumCPU() && os.Getenv("GOMAXPROCS") == "" {
		runtime.GOMAXPROCS(topology.AvailableLogicalCPUs)
	}
}

func numaNodeForProcessor(cpu Processor) (int, bool) {
	if err := getNumaProcessorNodeEx.Find(); err != nil {
		return -1, false
	}
	processor := processorNumber{Group: cpu.Group, Number: cpu.Number}
	var node uint16
	ret, _, _ := getNumaProcessorNodeEx.Call(uintptr(unsafe.Pointer(&processor)), uintptr(unsafe.Pointer(&node)))
	runtime.KeepAlive(&processor)
	if ret == 0 {
		return -1, false
	}
	return int(node), true
}

func numaAvailableMemoryForNode(node int) (uint64, bool) {
	if node < 0 || node > 255 || getNumaAvailableMemoryNode.Find() != nil {
		return 0, false
	}
	var available uint64
	ret, _, _ := getNumaAvailableMemoryNode.Call(uintptr(uint8(node)), uintptr(unsafe.Pointer(&available)))
	runtime.KeepAlive(&available)
	if ret == 0 {
		return 0, false
	}
	return available, true
}

func setThreadAffinity(thread windows.Handle, affinity groupAffinity) bool {
	ret, _, _ := setThreadGroupAffinity.Call(uintptr(thread), uintptr(unsafe.Pointer(&affinity)), 0)
	return ret != 0
}

func readGroupMasks() ([]groupMask, bool) {
	// RelationGroup returns one variable-length record. 64 KiB is ample for
	// Windows' maximum 64 processor groups and avoids a two-call race.
	buffer := make([]byte, 64*1024)
	size := uint32(len(buffer))
	ret, _, _ := getLogicalProcessorInformationEx.Call(
		relationGroup,
		uintptr(unsafe.Pointer(&buffer[0])),
		uintptr(unsafe.Pointer(&size)),
	)
	runtime.KeepAlive(buffer)
	if ret == 0 || size < 32 || int(size) > len(buffer) {
		return nil, false
	}
	return parseGroupMasks(buffer[:size]), true
}

func parseGroupMasks(data []byte) []groupMask {
	if len(data) < 32 || binary.LittleEndian.Uint32(data[0:4]) != relationGroup {
		return nil
	}
	recordSize := int(binary.LittleEndian.Uint32(data[4:8]))
	if recordSize < 32 || recordSize > len(data) {
		return nil
	}
	groupCount := int(binary.LittleEndian.Uint16(data[10:12]))
	const groupInfoOffset, groupInfoSize, maskOffset = 32, 48, 40
	if groupCount < 1 || groupInfoOffset+groupCount*groupInfoSize > recordSize {
		return nil
	}
	groups := make([]groupMask, 0, groupCount)
	for i := 0; i < groupCount; i++ {
		offset := groupInfoOffset + i*groupInfoSize
		mask := binary.LittleEndian.Uint64(data[offset+maskOffset : offset+maskOffset+8])
		if mask != 0 {
			groups = append(groups, groupMask{group: uint16(i), mask: mask})
		}
	}
	return groups
}

func platformPinWorker(workerIndex int) func() {
	t := platformTopology()
	if workerIndex < 0 {
		return func() {}
	}
	processors := t.CPUs
	if t.NUMAWorkerAffinityEnabled && len(t.WorkerCPUs) > 0 {
		processors = t.WorkerCPUs
	}
	if (len(t.Groups) <= 1 && !t.NUMAWorkerAffinityEnabled) || workerIndex >= len(processors) {
		return func() {}
	}
	runtime.LockOSThread()
	thread := windows.CurrentThread()
	target := processors[workerIndex]
	requested := groupAffinity{Mask: uintptr(1) << target.Number, Group: target.Group}
	var previous groupAffinity
	ret, _, _ := setThreadGroupAffinity.Call(uintptr(thread), uintptr(unsafe.Pointer(&requested)), uintptr(unsafe.Pointer(&previous)))
	if ret == 0 {
		runtime.UnlockOSThread()
		return func() {}
	}
	return func() {
		if setThreadAffinity(thread, previous) {
			runtime.UnlockOSThread()
			return
		}
		// Do not return a thread with unexpected affinity to the Go scheduler.
		// PinWorker's callers defer this cleanup as their worker goroutine exits;
		// leaving the goroutine locked makes the runtime retire the OS thread.
	}
}
