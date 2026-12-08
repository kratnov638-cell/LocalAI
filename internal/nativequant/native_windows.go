//go:build windows && amd64

// Package nativequant calls the project's MSVC AVX2/FMA quantization DLL.
package nativequant

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/cpu"
	"localai/internal/hwprofile"
)

var (
	loadOnce              sync.Once
	loadErr               error
	matvecAddrs           [16]uintptr
	matmulAddrs           [16]uintptr
	matvecManyAddrs       [16]uintptr
	nativeDLLVersion      = "unavailable"
	nativeKernelBuild     = "unavailable"
	nativeDLLPath         = ""
	nativeMaxThreads      = 8
	affinityAttemptsProc  *syscall.LazyProc
	affinitySucceededProc *syscall.LazyProc
	affinityFailuresProc  *syscall.LazyProc
	processorGroupsProc   *syscall.LazyProc
	matvecPoolWorkersProc *syscall.LazyProc
	matmulPoolWorkersProc *syscall.LazyProc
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

var matvecManySymbols = map[uint32]string{
	2:  "localai_q4_0_matvec_many",
	8:  "localai_q8_0_matvec_many",
	12: "localai_q4k_matvec_many",
	13: "localai_q5k_matvec_many",
	14: "localai_q6k_matvec_many",
}

func dllCandidates() []string {
	cwd, _ := os.Getwd()
	exe, _ := os.Executable()
	return dllCandidatesFor(os.Getenv("LOCALAI_NATIVE_QUANT_DLL"), cwd, filepath.Dir(exe))
}

// dllCandidatesFor keeps explicit configuration first, then prefers the exact
// FP32 v9 kernels, then v7, v6 and v5, regardless of whether a path was
// discovered from the working directory or the executable directory.
func dllCandidatesFor(explicit, cwd, exeDir string) []string {
	var paths []string
	var v9Paths, v7Paths, v6Paths, v5Paths []string
	if explicit != "" {
		paths = append(paths, explicit)
	}
	addAncestors := func(start string) {
		dir, err := filepath.Abs(start)
		if err != nil {
			return
		}
		for i := 0; i < 8; i++ {
			v9Paths = append(v9Paths, filepath.Join(dir, "engine", "native_quant_v9.dll"))
			v7Paths = append(v7Paths, filepath.Join(dir, "engine", "native_quant_v7.dll"))
			v6Paths = append(v6Paths, filepath.Join(dir, "engine", "native_quant_v6.dll"))
			v5Paths = append(v5Paths, filepath.Join(dir, "engine", "native_quant_v5.dll"))
			parent := filepath.Dir(dir)
			if parent == dir {
				break
			}
			dir = parent
		}
	}
	if cwd != "" {
		addAncestors(cwd)
	}
	if exeDir != "" {
		addAncestors(exeDir)
	}
	paths = append(paths, v9Paths...)
	paths = append(paths, v7Paths...)
	paths = append(paths, v6Paths...)
	paths = append(paths, v5Paths...)
	return paths
}

func load() {
	loadOnce.Do(func() {
		// The DLL contains AVX2 and FMA instructions. x/sys/cpu only reports
		// AVX2 when both the CPU and Windows XSAVE/XCR0 state support are present.
		if !cpu.X86.HasAVX || !cpu.X86.HasAVX2 || !cpu.X86.HasFMA {
			loadErr = fmt.Errorf("native AVX2/FMA kernels unsupported (AVX=%t AVX2=%t FMA=%t); using portable Go kernels", cpu.X86.HasAVX, cpu.X86.HasAVX2, cpu.X86.HasFMA)
			return
		}
		if os.Getenv("LOCALAI_DISABLE_NATIVE") == "1" {
			loadErr = errors.New("native kernels disabled by LOCALAI_DISABLE_NATIVE")
			return
		}
		var lastErr error
		seen := make(map[string]bool)
		for _, candidate := range dllCandidates() {
			key := strings.ToLower(filepath.Clean(candidate))
			if seen[key] {
				continue
			}
			seen[key] = true
			if st, err := os.Stat(candidate); err != nil || st.IsDir() {
				continue
			}
			dll := syscall.NewLazyDLL(candidate)
			if err := dll.Load(); err != nil {
				lastErr = fmt.Errorf("load %s: %w", candidate, err)
				continue
			}
			isV7 := false
			v7ABI := dll.NewProc("localai_v7_abi_version")
			if err := v7ABI.Find(); err == nil {
				version, _, _ := v7ABI.Call()
				isV7 = version == 7
			}
			if strings.EqualFold(filepath.Base(candidate), "native_quant_v7.dll") && !isV7 {
				lastErr = fmt.Errorf("native_quant_v7.dll has no valid v7 ABI marker: %s", candidate)
				continue
			}
			isV9 := false
			v9ABI := dll.NewProc("localai_v9_fp32_abi_version")
			if err := v9ABI.Find(); err == nil {
				version, _, _ := v9ABI.Call()
				isV9 = version == 9 && isV7
			}
			if strings.EqualFold(filepath.Base(candidate), "native_quant_v9.dll") && !isV9 {
				lastErr = fmt.Errorf("native_quant_v9.dll has no valid v9 FP32 ABI marker: %s", candidate)
				continue
			}
			candidateProcs := make(map[uint32]*syscall.LazyProc, len(symbols)+len(matmulSymbols)+len(matvecManySymbols))
			valid := true
			for typ, name := range symbols {
				p := dll.NewProc(name)
				if err := p.Find(); err != nil {
					lastErr = fmt.Errorf("%s missing from %s: %w", name, candidate, err)
					valid = false
					break
				}
				candidateProcs[typ] = p
			}
			if valid {
				for typ, name := range matmulSymbols {
					p := dll.NewProc(name)
					if err := p.Find(); err != nil {
						lastErr = fmt.Errorf("%s missing from %s: %w", name, candidate, err)
						valid = false
						break
					}
					candidateProcs[typ|0x100] = p
				}
			}
			if valid && isV7 {
				for typ, name := range matvecManySymbols {
					p := dll.NewProc(name)
					if err := p.Find(); err != nil {
						lastErr = fmt.Errorf("%s missing from %s: %w", name, candidate, err)
						valid = false
						break
					}
					candidateProcs[typ|0x200] = p
				}
			}
			if !valid {
				continue
			}
			capacity := dll.NewProc("localai_native_max_threads")
			if err := capacity.Find(); err != nil {
				capacity = dll.NewProc("localai_v6_max_threads")
				if err := capacity.Find(); err != nil {
					capacity = nil
				}
			}
			if capacity != nil {
				n, _, _ := capacity.Call()
				if n == 0 {
					lastErr = fmt.Errorf("v6 reported zero worker capacity: %s", candidate)
					continue
				}
				nativeMaxThreads = int(n)
				nativeDLLVersion = "v6"
				nativeKernelBuild = "v6"
				if isV7 {
					nativeDLLVersion = "v7"
					nativeKernelBuild = "v7"
				}
				if isV9 {
					nativeKernelBuild = "v9"
				}
				processorGroupsProc = dll.NewProc("localai_v6_processor_groups")
				if err := processorGroupsProc.Find(); err != nil {
					processorGroupsProc = nil
				}
				affinityAttemptsProc = dll.NewProc("localai_v6_affinity_attempted")
				if err := affinityAttemptsProc.Find(); err != nil {
					affinityAttemptsProc = nil
				}
				affinitySucceededProc = dll.NewProc("localai_v6_affinity_succeeded")
				if err := affinitySucceededProc.Find(); err != nil {
					affinitySucceededProc = nil
				}
				affinityFailuresProc = dll.NewProc("localai_native_affinity_failures")
				if err := affinityFailuresProc.Find(); err != nil {
					affinityFailuresProc = nil
				}
				matvecPoolWorkersProc = dll.NewProc("localai_v6_matvec_pool_workers")
				if err := matvecPoolWorkersProc.Find(); err != nil {
					matvecPoolWorkersProc = nil
				}
				matmulPoolWorkersProc = dll.NewProc("localai_v6_matmul_pool_workers")
				if err := matmulPoolWorkersProc.Find(); err != nil {
					matmulPoolWorkersProc = nil
				}
			} else if strings.EqualFold(filepath.Base(candidate), "native_quant_v6.dll") || isV7 {
				lastErr = fmt.Errorf("v6-compatible capacity export missing from %s", candidate)
				continue
			} else {
				nativeMaxThreads = 8
				nativeDLLVersion = "v5"
				nativeKernelBuild = "v5"
			}
			for typ := range symbols {
				matvecAddrs[typ] = candidateProcs[typ].Addr()
			}
			for typ := range matmulSymbols {
				matmulAddrs[typ] = candidateProcs[typ|0x100].Addr()
			}
			if isV7 {
				for typ := range matvecManySymbols {
					matvecManyAddrs[typ] = candidateProcs[typ|0x200].Addr()
				}
			}
			nativeDLLPath = candidate
			loadErr = nil
			return
		}
		if lastErr != nil {
			loadErr = lastErr
		} else {
			loadErr = errors.New("native_quant_v6.dll and native_quant_v5.dll not found")
		}
	})
}

// Status reports why the native backend is unavailable. A nil error means
// the DLL and all required exports were loaded successfully.
func Status() error {
	load()
	return loadErr
}

// NativeMaxThreads reports the selected DLL's worker capacity (v6 enumerates
// all active processor groups; v5 retains its historical eight-thread limit).
func NativeMaxThreads() int {
	load()
	if loadErr != nil {
		return 1
	}
	return nativeMaxThreads
}

// NativeDLLVersion reports the loaded ABI: v7, v6, v5, or unavailable.
// The v9 FP32 kernel DLL implements ABI v7 and therefore reports "v7" here.
func NativeDLLVersion() string { load(); return nativeDLLVersion }

// NativeKernelBuild reports the kernel generation actually loaded
// (v9, v7, v6, v5, or unavailable). v9 uses exact FP32 Q4_K/Q5_K activations.
func NativeKernelBuild() string { load(); return nativeKernelBuild }

// NativeDLLPath reports the path of the loaded native DLL, or "".
func NativeDLLPath() string { load(); return nativeDLLPath }

// NativeAffinityFailures reports failed SetThreadGroupAffinity attempts in v6.
func NativeAffinityFailures() uint32 {
	load()
	if loadErr != nil || affinityFailuresProc == nil {
		return 0
	}
	n, _, _ := affinityFailuresProc.Call()
	return uint32(n)
}

// NativeAffinityStats returns worker/caller affinity assignment attempts,
// successes and failures accumulated by the v6 native pools.
func NativeAffinityStats() (attempted, succeeded, failed uint32) {
	load()
	if loadErr != nil {
		return 0, 0, 0
	}
	if affinityAttemptsProc != nil {
		n, _, _ := affinityAttemptsProc.Call()
		attempted = uint32(n)
	}
	if affinitySucceededProc != nil {
		n, _, _ := affinitySucceededProc.Call()
		succeeded = uint32(n)
	}
	if affinityFailuresProc != nil {
		n, _, _ := affinityFailuresProc.Call()
		failed = uint32(n)
	}
	return
}

// NativeProcessorGroups reports the active Windows processor-group count.
func NativeProcessorGroups() uint32 {
	load()
	if loadErr != nil || processorGroupsProc == nil {
		return 0
	}
	n, _, _ := processorGroupsProc.Call()
	return uint32(n)
}

// NativePoolWorkerCounts reports the background worker counts created by the
// v6 MatVec and MatMul pools. It is primarily useful for topology diagnostics.
func NativePoolWorkerCounts() (matvec, matmul uint32) {
	load()
	if loadErr != nil {
		return 0, 0
	}
	if matvecPoolWorkersProc != nil {
		n, _, _ := matvecPoolWorkersProc.Call()
		matvec = uint32(n)
	}
	if matmulPoolWorkersProc != nil {
		n, _, _ := matmulPoolWorkersProc.Call()
		matmul = uint32(n)
	}
	return
}

func workerCount(requested int) int {
	capacity := NativeMaxThreads()
	if n, _ := hwprofile.CPUThreadsOverride(); n > 0 {
		requested = n
	}
	// The DLL's topology is the theoretical machine capacity. The Go probe
	// verifies which group/CPU assignments this process can actually use.
	if usable := hwprofile.WorkerLimit(); usable < capacity {
		capacity = usable
	}
	if requested < 1 {
		requested = capacity
	}
	if requested > capacity {
		requested = capacity
	}
	if requested < 1 {
		return 1
	}
	return requested
}

// NativeWorkers returns the requested count bounded by the loaded DLL capacity.
// With v6, zero selects all active logical processors across Windows groups.
func NativeWorkers(requested int) int { return workerCount(requested) }

func nativeMatVecLayout(cols int, typ uint32) (rowBytes int, supported bool, err error) {
	block, bytesPerBlock := 32, 18
	switch typ {
	case 2:
	case 8:
		bytesPerBlock = 34
	case 12:
		block, bytesPerBlock = 256, 144
	case 13:
		block, bytesPerBlock = 256, 176
	case 14:
		block, bytesPerBlock = 256, 210
	default:
		return 0, false, nil
	}
	if cols < block || cols%block != 0 {
		return 0, false, nil
	}
	maxInt := int(^uint(0) >> 1)
	blocks := cols / block
	if blocks > maxInt/bytesPerBlock {
		return 0, false, errors.New("native quantized matvec row size overflows int")
	}
	return blocks * bytesPerBlock, true, nil
}

func nativeMatVecBufferSize(rows, rowBytes int) (int, error) {
	maxInt := int(^uint(0) >> 1)
	if rows < 1 || rowBytes < 1 || rows > maxInt/rowBytes {
		return 0, errors.New("native quantized matvec buffer size overflows int")
	}
	return rows * rowBytes, nil
}

// MatVec runs an existing native quantized matrix-vector kernel. ok=false
// means the native path is unavailable or this tensor shape/type is unsupported;
// callers should use their portable implementation. Invalid raw tensor sizes
// are returned as errors rather than silently falling back.
func MatVec(raw []byte, x []float32, rows, cols int, typ uint32, threads int) (out []float32, ok bool, err error) {
	if _, supported := symbols[typ]; !supported || rows < 1 || cols < 1 {
		return nil, false, nil
	}
	rowBytes, layoutOK, layoutErr := nativeMatVecLayout(cols, typ)
	if layoutErr != nil {
		return nil, false, layoutErr
	}
	if !layoutOK {
		return nil, false, nil
	}
	expectedBytes, sizeErr := nativeMatVecBufferSize(rows, rowBytes)
	if sizeErr != nil {
		return nil, false, sizeErr
	}
	if len(x) != cols || len(raw) != expectedBytes {
		return nil, false, fmt.Errorf("native quantized matvec size mismatch: raw=%d expected=%d x=%d cols=%d", len(raw), expectedBytes, len(x), cols)
	}
	load()
	if loadErr != nil {
		return nil, false, nil
	}
	out = make([]float32, rows)
	used, err := MatVecInto(raw, x, out, rows, cols, typ, threads)
	if err != nil || !used {
		return nil, used, err
	}
	return out, true, nil
}

// MatVecInto writes a quantized matrix-vector product into caller-owned dst.
// dst must have exactly rows elements and must not overlap x. ok=false means
// the native path is unavailable or the format/shape is unsupported.
func MatVecInto(raw []byte, x, dst []float32, rows, cols int, typ uint32, threads int) (ok bool, err error) {
	if _, supported := symbols[typ]; !supported || rows < 1 || cols < 1 {
		return false, nil
	}
	rowBytes, layoutOK, layoutErr := nativeMatVecLayout(cols, typ)
	if layoutErr != nil {
		return false, layoutErr
	}
	if !layoutOK {
		return false, nil
	}
	expectedBytes, sizeErr := nativeMatVecBufferSize(rows, rowBytes)
	if sizeErr != nil {
		return false, sizeErr
	}
	if len(x) != cols || len(dst) != rows || len(raw) != expectedBytes {
		return false, fmt.Errorf("native quantized matvec size mismatch: raw=%d expected=%d x=%d cols=%d dst=%d rows=%d", len(raw), expectedBytes, len(x), cols, len(dst), rows)
	}
	load()
	if loadErr != nil || int(typ) >= len(matvecAddrs) || matvecAddrs[typ] == 0 {
		return false, nil
	}
	threads = workerCount(threads)
	// Void export; GetLastError is not a reliable failure signal. Fixed-arity
	// Syscall6 avoids LazyProc.Call's per-call variadic slice allocation.
	_, _, _ = syscall.Syscall6(
		matvecAddrs[typ],
		6,
		uintptr(unsafe.Pointer(&raw[0])),
		uintptr(unsafe.Pointer(&x[0])),
		uintptr(unsafe.Pointer(&dst[0])),
		uintptr(rows),
		uintptr(cols),
		uintptr(threads),
	)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(x)
	runtime.KeepAlive(dst)
	return true, nil
}

func transposeRowsToTokens(src, dst []float32, rows, tokens int) {
	if tokens == 1 || rows == 1 {
		copy(dst[:rows*tokens], src[:rows*tokens])
		return
	}
	const tile = 32
	for r0 := 0; r0 < rows; r0 += tile {
		rEnd := min(r0+tile, rows)
		for t0 := 0; t0 < tokens; t0 += tile {
			tEnd := min(t0+tile, tokens)
			for r := r0; r < rEnd; r++ {
				srcRow := src[r*tokens : r*tokens+tEnd]
				for t := t0; t < tEnd; t++ {
					dst[t*rows+r] = srcRow[t]
				}
			}
		}
	}
}

// MatVecManyInto computes the same independent MatVec operation for each
// input vector using the v7 native pool. vectors are [tokens,cols], nativeOut
// is [rows,tokens] (DLL ABI), and dst is [tokens,rows]. The output buffers must
// not overlap vectors or each other. Every destination element is overwritten.
func MatVecManyInto(raw []byte, vectors []float32, rows, cols, tokens int, typ uint32,
	threads int, nativeOut, dst []float32) (ok bool, err error) {
	if _, supported := matvecManySymbols[typ]; !supported || rows < 1 || cols < 1 || tokens < 1 {
		return false, nil
	}
	rowBytes, layoutOK, layoutErr := nativeMatVecLayout(cols, typ)
	if layoutErr != nil {
		return false, layoutErr
	}
	if !layoutOK {
		return false, nil
	}
	expectedRaw, sizeErr := nativeMatVecBufferSize(rows, rowBytes)
	if sizeErr != nil {
		return false, sizeErr
	}
	inputSize, sizeErr := checkedNativeProduct(tokens, cols)
	if sizeErr != nil {
		return false, sizeErr
	}
	outputSize, sizeErr := checkedNativeProduct(rows, tokens)
	if sizeErr != nil {
		return false, sizeErr
	}
	if len(raw) != expectedRaw || len(vectors) != inputSize || len(nativeOut) != outputSize || len(dst) != outputSize {
		return false, fmt.Errorf("native quantized matvec-many size mismatch: raw=%d/%d vectors=%d/%d native=%d/%d dst=%d/%d",
			len(raw), expectedRaw, len(vectors), inputSize, len(nativeOut), outputSize, len(dst), outputSize)
	}
	load()
	if loadErr != nil || nativeDLLVersion != "v7" || int(typ) >= len(matvecManyAddrs) || matvecManyAddrs[typ] == 0 {
		return false, nil
	}
	threads = workerCount(threads)
	result, _, _ := syscall.Syscall9(
		matvecManyAddrs[typ],
		7,
		uintptr(unsafe.Pointer(&raw[0])),
		uintptr(unsafe.Pointer(&vectors[0])),
		uintptr(unsafe.Pointer(&nativeOut[0])),
		uintptr(rows),
		uintptr(cols),
		uintptr(tokens),
		uintptr(threads),
		0,
		0,
	)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(vectors)
	runtime.KeepAlive(nativeOut)
	if result == 0 {
		return false, nil
	}
	transposeRowsToTokens(nativeOut, dst, rows, tokens)
	runtime.KeepAlive(dst)
	return true, nil
}

// MatMul computes W*X for X laid out as [tokens, cols]. The native ABI writes
// [rows, tokens], so this wrapper transposes into the engine's row-major
// [tokens, rows] convention. The caller bounds rows to keep packed weights
// temporary and output allocations small.
func MatMul(raw []byte, x []float32, rows, cols, tokens int, typ uint32, threads int) (out []float32, ok bool, err error) {
	if _, supported := matmulSymbols[typ]; !supported || rows < 1 || cols < 1 || tokens < 1 {
		return nil, false, nil
	}
	rowBytes, layoutOK, layoutErr := nativeMatVecLayout(cols, typ)
	if layoutErr != nil {
		return nil, false, layoutErr
	}
	if !layoutOK {
		return nil, false, nil
	}
	expectedRaw, sizeErr := nativeMatVecBufferSize(rows, rowBytes)
	if sizeErr != nil {
		return nil, false, sizeErr
	}
	inputSize, sizeErr := checkedNativeProduct(tokens, cols)
	if sizeErr != nil {
		return nil, false, sizeErr
	}
	nativeSize, sizeErr := checkedNativeProduct(rows, tokens)
	if sizeErr != nil {
		return nil, false, sizeErr
	}
	if len(x) != inputSize || len(raw) != expectedRaw {
		return nil, false, fmt.Errorf("native quantized matmul size mismatch: raw=%d rows=%d cols=%d tokens=%d input=%d", len(raw), rows, cols, tokens, len(x))
	}
	load()
	if loadErr != nil || int(typ) >= len(matmulAddrs) || matmulAddrs[typ] == 0 {
		return nil, false, nil
	}
	threads = workerCount(threads)
	nativeOut := make([]float32, nativeSize)
	_, _, _ = syscall.Syscall9(
		matmulAddrs[typ],
		7,
		uintptr(unsafe.Pointer(&raw[0])),
		uintptr(unsafe.Pointer(&x[0])),
		uintptr(unsafe.Pointer(&nativeOut[0])),
		uintptr(rows),
		uintptr(cols),
		uintptr(tokens),
		uintptr(threads),
		0,
		0,
	)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(x)
	runtime.KeepAlive(nativeOut)
	out = make([]float32, nativeSize)
	transposeRowsToTokens(nativeOut, out, rows, tokens)
	return out, true, nil
}

// MatMulInto runs the native batched quantized matrix kernel using caller-owned
// nativeOut and row-major dst buffers. nativeOut is laid out [rows,tokens], as
// required by the DLL ABI; dst is [tokens,rows]. The two buffers must not overlap.
func MatMulInto(raw []byte, x []float32, rows, cols, tokens int, typ uint32, threads int, nativeOut, dst []float32) (ok bool, err error) {
	if _, supported := matmulSymbols[typ]; !supported || rows < 1 || cols < 1 || tokens < 1 {
		return false, nil
	}
	rowBytes, layoutOK, layoutErr := nativeMatVecLayout(cols, typ)
	if layoutErr != nil {
		return false, layoutErr
	}
	if !layoutOK {
		return false, nil
	}
	expectedRaw, sizeErr := nativeMatVecBufferSize(rows, rowBytes)
	if sizeErr != nil {
		return false, sizeErr
	}
	inputSize, sizeErr := checkedNativeProduct(tokens, cols)
	if sizeErr != nil {
		return false, sizeErr
	}
	outputSize, sizeErr := checkedNativeProduct(rows, tokens)
	if sizeErr != nil {
		return false, sizeErr
	}
	if len(x) != inputSize || len(raw) != expectedRaw || len(nativeOut) != outputSize || len(dst) != outputSize {
		return false, fmt.Errorf("native quantized matmul-into size mismatch: raw=%d expected=%d input=%d/%d native=%d/%d dst=%d/%d", len(raw), expectedRaw, len(x), inputSize, len(nativeOut), outputSize, len(dst), outputSize)
	}
	load()
	if loadErr != nil || int(typ) >= len(matmulAddrs) || matmulAddrs[typ] == 0 {
		return false, nil
	}
	threads = workerCount(threads)
	_, _, _ = syscall.Syscall9(
		matmulAddrs[typ],
		7,
		uintptr(unsafe.Pointer(&raw[0])),
		uintptr(unsafe.Pointer(&x[0])),
		uintptr(unsafe.Pointer(&nativeOut[0])),
		uintptr(rows),
		uintptr(cols),
		uintptr(tokens),
		uintptr(threads),
		0,
		0,
	)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(x)
	runtime.KeepAlive(nativeOut)
	transposeRowsToTokens(nativeOut, dst, rows, tokens)
	return true, nil
}

func checkedNativeProduct(a, b int) (int, error) {
	if a < 0 || b < 0 {
		return 0, errors.New("negative native buffer size")
	}
	maxInt := int(^uint(0) >> 1)
	if a != 0 && b > maxInt/a {
		return 0, errors.New("native buffer size overflows int")
	}
	return a * b, nil
}
