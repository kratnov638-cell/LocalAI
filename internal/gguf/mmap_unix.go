//go:build linux || darwin || freebsd || openbsd || netbsd || dragonfly || solaris || aix

package gguf

import (
	"errors"
	"math"
	"os"
	"syscall"
)

func mapFile(file *os.File, size int64) ([]byte, func() error, error) {
	if file == nil || size <= 0 || uint64(size) > uint64(math.MaxInt) {
		return nil, nil, errors.New("GGUF file is too large or invalid for a Unix memory map")
	}
	mapped, err := syscall.Mmap(int(file.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, nil, err
	}
	return mapped, func() error { return syscall.Munmap(mapped) }, nil
}
