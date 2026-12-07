//go:build !windows

package hwprofile

func memoryStatus() (uint64, uint64) { return 0, 0 }
