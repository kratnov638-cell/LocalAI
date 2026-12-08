//go:build !windows

package hwprofile

import (
	"os"
	"strconv"
)

func memoryStatus() (uint64, uint64) { return 0, 0 }

func platformCPUThreadsOverride() (int, bool) {
	raw := os.Getenv("LOCALAI_CPU_THREADS")
	if raw == "" {
		return 0, false
	}
	if n, err := strconv.Atoi(raw); err == nil && n > 0 {
		return n, true
	}
	return 0, true
}
