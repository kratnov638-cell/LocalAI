//go:build windows && amd64

// Package ssmnative exposes an opt-in SSM update kernel from the isolated
// native ABI v8 candidate. It never participates in production DLL discovery.
package ssmnative

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/cpu"
)

var (
	loadOnce sync.Once
	loadErr  error
	update   *syscall.LazyProc
)

func load() {
	loadOnce.Do(func() {
		if !cpu.X86.HasAVX || !cpu.X86.HasAVX2 {
			loadErr = fmt.Errorf("native SSM candidate requires AVX2 (AVX=%t AVX2=%t)", cpu.X86.HasAVX, cpu.X86.HasAVX2)
			return
		}
		path := os.Getenv("LOCALAI_QWEN38_V8_DLL")
		if path == "" {
			loadErr = errors.New("LOCALAI_QWEN38_V8_DLL must explicitly name the isolated ABI v8 candidate DLL")
			return
		}
		dll := syscall.NewLazyDLL(path)
		if err := dll.Load(); err != nil {
			loadErr = fmt.Errorf("load native SSM candidate %q: %w", path, err)
			return
		}
		abi := dll.NewProc("localai_v8_abi_version")
		if err := abi.Find(); err != nil {
			loadErr = fmt.Errorf("candidate has no v8 ABI marker: %w", err)
			return
		}
		version, _, _ := abi.Call()
		if version != 8 {
			loadErr = fmt.Errorf("candidate ABI mismatch: got %d, want 8", version)
			return
		}
		update = dll.NewProc("localai_qwen35_ssm_update_f32_v1")
		if err := update.Find(); err != nil {
			loadErr = fmt.Errorf("candidate missing native SSM update export: %w", err)
		}
	})
}

// Status reports whether the explicitly configured experimental v8 DLL has
// the AVX2 SSM export.
func Status() error { load(); return loadErr }

// UpdateRange applies the recurrent update to heads in [headStart, headEnd).
// Factors contains exactly one already-rounded float32 decay factor per head in
// the requested range. The caller owns all buffers; no slice may overlap any
// other slice. Scratch buffers are reused for each head in the range.
func UpdateRange(state, qv, kv, v, beta, factors, core, predicted, delta []float32,
	headCount, headStart, headEnd, keyDim, valueDim int) error {
	maxInt := int(^uint(0) >> 1)
	maxInt32 := int(^uint32(0) >> 1)
	if headCount < 1 || headStart < 0 || headEnd <= headStart || headEnd > headCount || keyDim < 1 || valueDim < 1 {
		return errors.New("native SSM: invalid dimensions or head range")
	}
	if headCount > maxInt32 || headStart > maxInt32 || headEnd > maxInt32 || keyDim > maxInt32 || valueDim > maxInt32 {
		return errors.New("native SSM: dimensions exceed the native ABI int32 range")
	}
	if headCount > maxInt/keyDim || headCount*keyDim > maxInt/valueDim || headCount > maxInt/valueDim {
		return errors.New("native SSM: dimensions overflow platform int")
	}
	stateNeed := headCount * keyDim * valueDim
	qvNeed := headCount * keyDim
	coreNeed := headCount * valueDim
	if len(state) < stateNeed || len(qv) < qvNeed || len(kv) < qvNeed || len(v) < coreNeed ||
		len(beta) < headCount || len(factors) < headEnd-headStart || len(core) < coreNeed ||
		len(predicted) < valueDim || len(delta) < valueDim {
		return errors.New("native SSM: one or more input buffers are too short")
	}
	load()
	if loadErr != nil {
		return loadErr
	}
	args := [14]uintptr{
		uintptr(unsafe.Pointer(&state[0])), uintptr(unsafe.Pointer(&qv[0])),
		uintptr(unsafe.Pointer(&kv[0])), uintptr(unsafe.Pointer(&v[0])),
		uintptr(unsafe.Pointer(&beta[0])), uintptr(unsafe.Pointer(&factors[0])),
		uintptr(unsafe.Pointer(&core[0])), uintptr(unsafe.Pointer(&predicted[0])),
		uintptr(unsafe.Pointer(&delta[0])), uintptr(headCount), uintptr(headStart),
		uintptr(headEnd), uintptr(keyDim), uintptr(valueDim),
	}
	result, _, callErr := syscall.SyscallN(update.Addr(), args[:]...)
	runtime.KeepAlive(state)
	runtime.KeepAlive(qv)
	runtime.KeepAlive(kv)
	runtime.KeepAlive(v)
	runtime.KeepAlive(beta)
	runtime.KeepAlive(factors)
	runtime.KeepAlive(core)
	runtime.KeepAlive(predicted)
	runtime.KeepAlive(delta)
	if callErr != 0 {
		return fmt.Errorf("native SSM ABI call failed: %w", callErr)
	}
	if result != 1 {
		return errors.New("native SSM: candidate rejected its inputs or failed")
	}
	return nil
}
