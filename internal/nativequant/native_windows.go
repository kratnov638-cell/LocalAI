//go:build windows && amd64

// Package nativequant calls the project's existing MSVC AVX2/FMA DLL.
// The C++ implementation and its exported ABI are intentionally left alone.
package nativequant

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"syscall"
	"unsafe"
)

var (
	loadOnce sync.Once
	loadErr  error
	procs    map[uint32]*syscall.LazyProc
)

var symbols = map[uint32]string{
	2:  "localai_q4_0_matvec",
	8:  "localai_q8_0_matvec",
	12: "localai_q4k_matvec",
	13: "localai_q5k_matvec",
	14: "localai_q6k_matvec",
}

var matmulSymbols = map[uint32]string{
	2:  "localai_q4_0_matmul",
	8:  "localai_q8_0_matmul",
	12: "localai_q4k_matmul",
	13: "localai_q5k_matmul",
	14: "localai_q6k_matmul",
}

func dllCandidates() []string {
	var paths []string
	if p := os.Getenv("LOCALAI_NATIVE_QUANT_DLL"); p != "" {
		paths = append(paths, p)
	}
	addAncestors := func(start string) {
		dir, err := filepath.Abs(start)
		if err != nil {
			return
		}
		for i := 0; i < 8; i++ {
			paths = append(paths, filepath.Join(dir, "engine", "native_quant_v5.dll"))
			parent := filepath.Dir(dir)
			if parent == dir {
				break
			}
			dir = parent
		}
	}
	if cwd, err := os.Getwd(); err == nil {
		addAncestors(cwd)
	}
	if exe, err := os.Executable(); err == nil {
		addAncestors(filepath.Dir(exe))
	}
	return paths
}

func load() {
	loadOnce.Do(func() {
		if os.Getenv("LOCALAI_DISABLE_NATIVE") == "1" {
			loadErr = errors.New("native kernels disabled by LOCALAI_DISABLE_NATIVE")
			return
		}
		var dll *syscall.LazyDLL
		var selected string
		for _, candidate := range dllCandidates() {
			if st, err := os.Stat(candidate); err == nil && !st.IsDir() {
				selected = candidate
				break
			}
		}
		if selected == "" {
			loadErr = errors.New("native_quant_v5.dll not found")
			return
		}
		dll = syscall.NewLazyDLL(selected)
		if err := dll.Load(); err != nil {
			loadErr = fmt.Errorf("load %s: %w", selected, err)
			return
		}
		procs = make(map[uint32]*syscall.LazyProc, len(symbols)+len(matmulSymbols))
		for typ, name := range symbols {
			p := dll.NewProc(name)
			if err := p.Find(); err != nil {
				loadErr = fmt.Errorf("%s missing from %s: %w", name, selected, err)
				procs = nil
				return
			}
			procs[typ] = p
		}
		for typ, name := range matmulSymbols {
			p := dll.NewProc(name)
			if err := p.Find(); err != nil {
				loadErr = fmt.Errorf("%s missing from %s: %w", name, selected, err)
				procs = nil
				return
			}
			procs[typ|0x100] = p
		}
	})
}

// Status reports why the native backend is unavailable. A nil error means
// the DLL and all required exports were loaded successfully.
func Status() error {
	load()
	return loadErr
}

// MatVec runs an existing native quantized matrix-vector kernel. ok=false
// means the native path is unavailable or this tensor shape/type is unsupported;
// callers should use their portable implementation. Invalid raw tensor sizes
// are returned as errors rather than silently falling back.
func MatVec(raw []byte, x []float32, rows, cols int, typ uint32, threads int) (out []float32, ok bool, err error) {
	if _, supported := symbols[typ]; !supported || rows < 1 || cols < 1 {
		return nil, false, nil
	}
	block, bytesPerBlock := 32, 18
	switch typ {
	case 8:
		bytesPerBlock = 34
	case 12:
		block, bytesPerBlock = 256, 144
	case 13:
		block, bytesPerBlock = 256, 176
	case 14:
		block, bytesPerBlock = 256, 210
	}
	if cols < block || cols%block != 0 {
		return nil, false, nil
	}
	rowBytes := cols / block * bytesPerBlock
	if len(x) != cols || len(raw) != rows*rowBytes {
		return nil, false, fmt.Errorf("native quantized matvec size mismatch: raw=%d expected=%d x=%d cols=%d", len(raw), rows*rowBytes, len(x), cols)
	}
	load()
	if loadErr != nil {
		return nil, false, nil
	}
	if threads < 1 {
		threads = runtime.NumCPU()
	}
	if threads > 8 {
		threads = 8
	}
	out = make([]float32, rows)
	_, _, callErr := procs[typ].Call(
		uintptr(unsafe.Pointer(&raw[0])),
		uintptr(unsafe.Pointer(&x[0])),
		uintptr(unsafe.Pointer(&out[0])),
		uintptr(rows), uintptr(cols), uintptr(threads),
	)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(x)
	runtime.KeepAlive(out)
	if callErr != syscall.Errno(0) {
		// These exports return void; a nonzero last-error value is not a reliable
		// failure signal, so do not treat it as a call failure.
	}
	return out, true, nil
}

// MatMul computes W*X for X laid out as [tokens, cols]. The native ABI writes
// [rows, tokens], so this wrapper transposes into the engine's row-major
// [tokens, rows] convention. The caller bounds rows to keep packed weights
// temporary and output allocations small.
func MatMul(raw []byte, x []float32, rows, cols, tokens int, typ uint32, threads int) (out []float32, ok bool, err error) {
	if _, supported := matmulSymbols[typ]; !supported || rows < 1 || cols < 1 || tokens < 1 {
		return nil, false, nil
	}
	block, bytesPerBlock := 32, 18
	switch typ {
	case 8:
		bytesPerBlock = 34
	case 12:
		block, bytesPerBlock = 256, 144
	case 13:
		block, bytesPerBlock = 256, 176
	case 14:
		block, bytesPerBlock = 256, 210
	}
	if cols < block || cols%block != 0 {
		return nil, false, nil
	}
	if len(x) != tokens*cols || len(raw) != rows*(cols/block*bytesPerBlock) {
		return nil, false, fmt.Errorf("native quantized matmul size mismatch: raw=%d rows=%d cols=%d tokens=%d input=%d", len(raw), rows, cols, tokens, len(x))
	}
	load()
	if loadErr != nil {
		return nil, false, nil
	}
	if threads < 1 {
		threads = runtime.NumCPU()
	}
	if threads > 8 {
		threads = 8
	}
	nativeOut := make([]float32, rows*tokens)
	_, _, callErr := procs[typ|0x100].Call(
		uintptr(unsafe.Pointer(&raw[0])), uintptr(unsafe.Pointer(&x[0])),
		uintptr(unsafe.Pointer(&nativeOut[0])), uintptr(rows), uintptr(cols), uintptr(tokens), uintptr(threads),
	)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(x)
	runtime.KeepAlive(nativeOut)
	if callErr != syscall.Errno(0) {
		// Void export; GetLastError is not a reliable failure signal.
	}
	out = make([]float32, tokens*rows)
	for r := 0; r < rows; r++ {
		for token := 0; token < tokens; token++ {
			out[token*rows+r] = nativeOut[r*tokens+token]
		}
	}
	return out, true, nil
}
