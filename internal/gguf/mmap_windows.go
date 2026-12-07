//go:build windows

package gguf

import (
	"errors"
	"math"
	"os"
	"runtime"
	"unsafe"

	"golang.org/x/sys/windows"
)

//go:nocheckptr
func mappedBytes(address uintptr, size int) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(address)), size)
}

//go:nocheckptr
func mapFile(file *os.File, size int64) ([]byte, func() error, error) {
	if file == nil || size <= 0 || uint64(size) > uint64(math.MaxInt) {
		return nil, nil, errors.New("GGUF file is too large or invalid for a Windows memory map")
	}
	length := uint64(size)
	mapping, err := windows.CreateFileMapping(
		windows.Handle(file.Fd()), nil, windows.PAGE_READONLY,
		uint32(length>>32), uint32(length), nil,
	)
	if err != nil {
		return nil, nil, err
	}
	address, err := windows.MapViewOfFile(mapping, windows.FILE_MAP_READ, 0, 0, uintptr(size))
	if err != nil {
		_ = windows.CloseHandle(mapping)
		return nil, nil, err
	}
	mapped := mappedBytes(address, int(size))
	viewOpen, mappingOpen := true, true
	unmap := func() error {
		var unmapErr, closeErr error
		if viewOpen {
			unmapErr = windows.UnmapViewOfFile(address)
			if unmapErr == nil {
				viewOpen = false
			}
		}
		if mappingOpen {
			closeErr = windows.CloseHandle(mapping)
			if closeErr == nil {
				mappingOpen = false
			}
		}
		if unmapErr != nil {
			return unmapErr
		}
		return closeErr
	}
	runtime.KeepAlive(file)
	return mapped, unmap, nil
}
