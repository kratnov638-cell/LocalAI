//go:build !windows || !amd64

package hwprofile

import "runtime"

func platformTopology() Topology { return fallbackTopology() }

func platformAvailableLogicalCPUs() int {
	n := runtime.NumCPU()
	if n < 1 {
		return 1
	}
	return n
}

func platformPinWorker(int) func() { return func() {} }
