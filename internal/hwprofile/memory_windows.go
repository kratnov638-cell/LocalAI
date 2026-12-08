//go:build windows

package hwprofile

import (
	"os"
	"strconv"
	"sync"
	"syscall"
	"unsafe"
)

type memoryStatusEx struct {
	Length               uint32
	MemoryLoad           uint32
	TotalPhys            uint64
	AvailPhys            uint64
	TotalPageFile        uint64
	AvailPageFile        uint64
	TotalVirtual         uint64
	AvailVirtual         uint64
	AvailExtendedVirtual uint64
}

var (
	globalMemoryStatusEx    = syscall.NewLazyDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")
	getEnvironmentVariableW = syscall.NewLazyDLL("kernel32.dll").NewProc("GetEnvironmentVariableW")
	getEnvOnce              sync.Once
	getEnvAddr              uintptr
	cpuThreadsEnvName       = [...]uint16{'L', 'O', 'C', 'A', 'L', 'A', 'I', '_', 'C', 'P', 'U', '_', 'T', 'H', 'R', 'E', 'A', 'D', 'S', 0}
)

func memoryStatus() (uint64, uint64) {
	status := memoryStatusEx{Length: uint32(unsafe.Sizeof(memoryStatusEx{}))}
	ret, _, _ := globalMemoryStatusEx.Call(uintptr(unsafe.Pointer(&status)))
	if ret == 0 {
		return 0, 0
	}
	return status.TotalPhys, status.AvailPhys
}

func platformCPUThreadsOverride() (int, bool) {
	getEnvOnce.Do(func() {
		if getEnvironmentVariableW.Find() == nil {
			getEnvAddr = getEnvironmentVariableW.Addr()
		}
	})
	if getEnvAddr == 0 {
		raw := os.Getenv("LOCALAI_CPU_THREADS")
		if raw == "" {
			return 0, false
		}
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			return n, true
		}
		return 0, true
	}
	var buf [32]uint16
	r, _, _ := syscall.Syscall(
		getEnvAddr,
		3,
		uintptr(unsafe.Pointer(&cpuThreadsEnvName[0])),
		uintptr(unsafe.Pointer(&buf[0])),
		uintptr(len(buf)),
	)
	if r == 0 {
		return 0, false
	}
	if r >= uintptr(len(buf)) {
		raw := os.Getenv("LOCALAI_CPU_THREADS")
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			return n, true
		}
		return 0, raw != ""
	}
	maxInt := int(^uint(0) >> 1)
	i := 0
	if buf[0] == '+' {
		if r == 1 {
			return 0, true
		}
		i = 1
	}
	val := 0
	for ; i < int(r); i++ {
		ch := buf[i]
		if ch < '0' || ch > '9' {
			return 0, true
		}
		digit := int(ch - '0')
		if val > (maxInt-digit)/10 {
			return 0, true
		}
		val = val*10 + digit
	}
	return val, true
}
