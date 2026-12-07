//go:build windows && amd64

// Package lowbitnative loads only an explicitly named experimental ABI v8
// low-bit DLL. It never participates in production native DLL discovery.
package lowbitnative

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/cpu"
	"localai/internal/experimental/lowbit"
)

var (
	loadOnce      sync.Once
	loadErr       error
	version       uint32
	affine3       *syscall.LazyProc
	affine4       *syscall.LazyProc
	q8Q15         *syscall.LazyProc
	q4kQ15        *syscall.LazyProc
	q6kMatMulMany *syscall.LazyProc
	q8MatMulMany  *syscall.LazyProc
	q6kMatMulK2   *syscall.LazyProc
	q8MatMulK2    *syscall.LazyProc
)

func load() {
	loadOnce.Do(func() {
		if !cpu.X86.HasAVX || !cpu.X86.HasAVX2 || !cpu.X86.HasFMA {
			loadErr = fmt.Errorf("low-bit v8 requires AVX2 and FMA (AVX=%t AVX2=%t FMA=%t)", cpu.X86.HasAVX, cpu.X86.HasAVX2, cpu.X86.HasFMA)
			return
		}
		path := os.Getenv("LOCALAI_QWEN38_V8_DLL")
		if path == "" {
			loadErr = errors.New("LOCALAI_QWEN38_V8_DLL must explicitly name the experimental candidate DLL")
			return
		}
		dll := syscall.NewLazyDLL(path)
		if err := dll.Load(); err != nil {
			loadErr = fmt.Errorf("load low-bit v8 candidate %q: %w", path, err)
			return
		}
		abi := dll.NewProc("localai_v8_abi_version")
		if err := abi.Find(); err != nil {
			loadErr = fmt.Errorf("candidate has no v8 ABI marker: %w", err)
			return
		}
		got, _, _ := abi.Call()
		if got != 8 {
			loadErr = fmt.Errorf("candidate ABI mismatch: got %d, want 8", got)
			return
		}
		affine3 = dll.NewProc("localai_affine3_32_planar_matvec")
		if err := affine3.Find(); err != nil {
			loadErr = fmt.Errorf("candidate missing Affine3_32 export: %w", err)
			return
		}
		affine4 = dll.NewProc("localai_affine4_64_matvec")
		if err := affine4.Find(); err != nil {
			loadErr = fmt.Errorf("candidate missing Affine4_64 export: %w", err)
			return
		}
		q8Q15 = dll.NewProc("localai_q8_0_q15_matvec")
		if err := q8Q15.Find(); err != nil {
			loadErr = fmt.Errorf("candidate missing Q8_0 Q15 export: %w", err)
			return
		}
		q4kQ15 = dll.NewProc("localai_q4k_q15_matvec_v8")
		if err := q4kQ15.Find(); err != nil {
			loadErr = fmt.Errorf("candidate missing Q4_K Q15 export: %w", err)
			return
		}
		for _, item := range []struct {
			name string
			dst  **syscall.LazyProc
		}{
			{"localai_q6k_matmul_many_v8", &q6kMatMulMany},
			{"localai_q8_0_matmul_many_v8", &q8MatMulMany},
			{"localai_q6k_matmul_many_k2_v8", &q6kMatMulK2},
			{"localai_q8_0_matmul_many_k2_v8", &q8MatMulK2},
		} {
			*item.dst = dll.NewProc(item.name)
			if err := (*item.dst).Find(); err != nil {
				loadErr = fmt.Errorf("candidate missing %s export: %w", item.name, err)
				return
			}
		}
		version = uint32(got)
	})
}

// MatVecQ8Q15 computes a Q8_0 matrix-vector product with per-16-value Q15
// activation quantization. raw is the original GGUF Q8_0 matrix payload.
func MatVecQ8Q15(raw []byte, rows, cols int, x []float32, threads int) ([]float32, error) {
	maxInt := int(^uint(0) >> 1)
	if rows <= 0 || cols < 32 || cols%32 != 0 || len(x) != cols || threads < 1 || cols/32 > maxInt/34 {
		return nil, lowbit.ErrInvalidInput
	}
	rowBytes := (cols / 32) * 34
	if rows > maxInt/rowBytes || len(raw) != rows*rowBytes {
		return nil, lowbit.ErrInvalidInput
	}
	load()
	if loadErr != nil {
		return nil, loadErr
	}
	out := make([]float32, rows)
	result, _, _ := q8Q15.Call(
		uintptr(unsafe.Pointer(&raw[0])), uintptr(unsafe.Pointer(&x[0])),
		uintptr(unsafe.Pointer(&out[0])), uintptr(rows), uintptr(cols), uintptr(threads),
	)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(x)
	runtime.KeepAlive(out)
	if result != 1 {
		return nil, errors.New("low-bit v8 Q8_0 Q15 MatVec rejected its input or failed")
	}
	return out, nil
}

// MatVecQ4KQ15 computes a Q4_K matrix-vector product using per-16-value Q15
// activation quantization. It is available only through the explicitly named
// experimental ABI v8 candidate and never changes production DLL selection.
func MatVecQ4KQ15(raw []byte, rows, cols int, x []float32, threads int) ([]float32, error) {
	if err := validateQ4KQ15(raw, rows, cols, x, threads, rows); err != nil {
		return nil, err
	}
	out := make([]float32, rows)
	if err := MatVecQ4KQ15Into(raw, rows, cols, x, threads, out); err != nil {
		return nil, err
	}
	return out, nil
}

// MatVecQ4KQ15Into computes a Q4_K matrix-vector product directly into dst
// using per-16-value Q15 activation quantization. dst must have exactly rows
// elements and must not overlap raw or x. It uses only the explicitly named
// experimental ABI v8 candidate. dst may be partially overwritten if the
// native kernel reports a failure after starting execution.
func MatVecQ4KQ15Into(raw []byte, rows, cols int, x []float32, threads int, dst []float32) error {
	if err := validateQ4KQ15(raw, rows, cols, x, threads, len(dst)); err != nil {
		return err
	}
	floatBytes := uintptr(unsafe.Sizeof(float32(0)))
	if uintptr(len(x)) > ^uintptr(0)/floatBytes || uintptr(len(dst)) > ^uintptr(0)/floatBytes {
		return lowbit.ErrInvalidInput
	}
	rawPtr := unsafe.Pointer(&raw[0])
	xPtr := unsafe.Pointer(&x[0])
	dstPtr := unsafe.Pointer(&dst[0])
	if lowbitRangesOverlap(rawPtr, uintptr(len(raw)), dstPtr, uintptr(len(dst))*floatBytes) ||
		lowbitRangesOverlap(xPtr, uintptr(len(x))*floatBytes, dstPtr, uintptr(len(dst))*floatBytes) {
		return lowbit.ErrInvalidInput
	}
	load()
	if loadErr != nil {
		return loadErr
	}
	// Use the fixed-arity syscall entry point: LazyProc.Call's variadic argument
	// slice escapes to the heap on every projection. The export has exactly six
	// uintptr-compatible arguments, so Syscall6 avoids that per-call allocation.
	result, _, _ := syscall.Syscall6(
		q4kQ15.Addr(), 6, uintptr(rawPtr), uintptr(xPtr), uintptr(dstPtr),
		uintptr(rows), uintptr(cols), uintptr(threads),
	)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(x)
	runtime.KeepAlive(dst)
	if result != 1 {
		return errors.New("low-bit v8 Q4_K Q15 MatVec rejected its input or failed")
	}
	return nil
}

func validateQ4KQ15(raw []byte, rows, cols int, x []float32, threads, dstLen int) error {
	maxInt := int(^uint(0) >> 1)
	maxInt32 := int(^uint32(0) >> 1)
	if rows <= 0 || rows > maxInt32 || cols < 256 || cols > maxInt32 || cols%256 != 0 ||
		len(x) != cols || dstLen != rows || threads < 1 || threads > maxInt32 || cols/256 > maxInt/144 {
		return lowbit.ErrInvalidInput
	}
	rowBytes := (cols / 256) * 144
	if rows > maxInt/rowBytes || len(raw) != rows*rowBytes {
		return lowbit.ErrInvalidInput
	}
	return nil
}

// Status reports whether the explicitly configured experimental candidate is
// available. An empty environment variable never falls back to production.
func Status() error { load(); return loadErr }

func ABIVersion() uint32 { load(); return version }

func lowbitRangesOverlap(a unsafe.Pointer, aBytes uintptr, b unsafe.Pointer, bBytes uintptr) bool {
	if aBytes == 0 || bBytes == 0 {
		return false
	}
	maxUintptr := ^uintptr(0)
	aStart, bStart := uintptr(a), uintptr(b)
	if aBytes > maxUintptr-aStart || bBytes > maxUintptr-bStart {
		return true
	}
	aEnd, bEnd := aStart+aBytes, bStart+bBytes
	return aStart < bEnd && bStart < aEnd
}

// MatMulManyInto computes Q6_K or Q8_0 W*X with one packed weight row shared
// across all token vectors. nativeOut uses the DLL's [rows,tokens] layout;
// dst receives [tokens,rows], matching the engine's batched MatVec convention.
// Set microtile2 to use the two-token fused kernel; otherwise the full-K kernel
// is used. This API is experimental and never changes production DLL selection.
func MatMulManyInto(raw []byte, vectors []float32, rows, cols, tokens int, typ uint32,
	threads int, microtile2 bool, nativeOut, dst []float32) (bool, error) {
	maxInt := int(^uint(0) >> 1)
	block, bytesPerBlock := 0, 0
	var proc *syscall.LazyProc
	switch typ {
	case 8: // GGML_TYPE_Q8_0
		block, bytesPerBlock = 32, 34
	case 14: // GGML_TYPE_Q6_K
		block, bytesPerBlock = 256, 210
	default:
		return false, nil
	}
	if rows < 1 || cols < block || cols%block != 0 || tokens < 1 || threads < 1 {
		return false, lowbit.ErrInvalidInput
	}
	blocks := cols / block
	if blocks > maxInt/bytesPerBlock {
		return false, lowbit.ErrInvalidInput
	}
	rowBytes := blocks * bytesPerBlock
	if rows > maxInt/rowBytes || len(raw) != rows*rowBytes ||
		tokens > maxInt/cols || len(vectors) != tokens*cols ||
		tokens > maxInt/rows || len(nativeOut) != rows*tokens || len(dst) != rows*tokens {
		return false, lowbit.ErrInvalidInput
	}
	floatBytes := uintptr(unsafe.Sizeof(float32(0)))
	if uintptr(len(vectors)) > ^uintptr(0)/floatBytes || uintptr(len(nativeOut)) > ^uintptr(0)/floatBytes || uintptr(len(dst)) > ^uintptr(0)/floatBytes {
		return false, lowbit.ErrInvalidInput
	}
	rawPtr := unsafe.Pointer(&raw[0])
	vectorPtr := unsafe.Pointer(&vectors[0])
	nativePtr := unsafe.Pointer(&nativeOut[0])
	dstPtr := unsafe.Pointer(&dst[0])
	rawBytes := uintptr(len(raw))
	vectorBytes := uintptr(len(vectors)) * floatBytes
	nativeBytes := uintptr(len(nativeOut)) * floatBytes
	dstBytes := uintptr(len(dst)) * floatBytes
	if lowbitRangesOverlap(rawPtr, rawBytes, vectorPtr, vectorBytes) ||
		lowbitRangesOverlap(rawPtr, rawBytes, nativePtr, nativeBytes) ||
		lowbitRangesOverlap(rawPtr, rawBytes, dstPtr, dstBytes) ||
		lowbitRangesOverlap(vectorPtr, vectorBytes, nativePtr, nativeBytes) ||
		lowbitRangesOverlap(vectorPtr, vectorBytes, dstPtr, dstBytes) ||
		lowbitRangesOverlap(nativePtr, nativeBytes, dstPtr, dstBytes) {
		return false, lowbit.ErrInvalidInput
	}
	load()
	if loadErr != nil {
		return false, loadErr
	}
	if typ == 8 {
		proc = q8MatMulMany
		if microtile2 {
			proc = q8MatMulK2
		}
	} else {
		proc = q6kMatMulMany
		if microtile2 {
			proc = q6kMatMulK2
		}
	}
	if proc == nil {
		return false, errors.New("low-bit v8 MatMulMany export unavailable")
	}
	result, _, _ := proc.Call(
		uintptr(unsafe.Pointer(&raw[0])), uintptr(unsafe.Pointer(&vectors[0])),
		uintptr(unsafe.Pointer(&nativeOut[0])), uintptr(rows), uintptr(cols),
		uintptr(tokens), uintptr(threads),
	)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(vectors)
	runtime.KeepAlive(nativeOut)
	if result != 1 {
		return false, errors.New("low-bit v8 MatMulMany rejected its input or failed")
	}
	for row := 0; row < rows; row++ {
		for token := 0; token < tokens; token++ {
			dst[token*rows+row] = nativeOut[row*tokens+token]
		}
	}
	runtime.KeepAlive(dst)
	return true, nil
}

// MatVec computes a matrix-vector product with the isolated ABI v8 candidate.
// Affine3_32 input must already be transposed to its 3-plane layout.
func MatVec(packed []byte, rows, cols int, x []float32, format3 bool,
	mode lowbit.ActivationMode, threads int) ([]float32, error) {
	if rows <= 0 || cols <= 0 || len(x) != cols || threads < 1 ||
		(mode != lowbit.ActivationQ8Group32 && mode != lowbit.ActivationQ15Group16) {
		return nil, lowbit.ErrInvalidInput
	}
	groupSize, groupBytes := lowbit.Affine4GroupSize, lowbit.Affine4GroupBytes
	if format3 {
		groupSize, groupBytes = lowbit.Affine3GroupSize, lowbit.Affine3GroupBytes
	}
	if cols%groupSize != 0 || rows > int(^uint(0)>>1)/cols || rows*(cols/groupSize) > int(^uint(0)>>1)/groupBytes || len(packed) != rows*(cols/groupSize)*groupBytes {
		return nil, lowbit.ErrInvalidInput
	}
	load()
	if loadErr != nil {
		return nil, loadErr
	}
	proc := affine4
	if format3 {
		proc = affine3
	}
	if proc == nil {
		return nil, errors.New("low-bit v8 candidate export unavailable")
	}
	out := make([]float32, rows)
	result, _, _ := proc.Call(
		uintptr(unsafe.Pointer(&packed[0])), uintptr(unsafe.Pointer(&x[0])),
		uintptr(unsafe.Pointer(&out[0])), uintptr(rows), uintptr(cols),
		uintptr(mode), uintptr(threads),
	)
	runtime.KeepAlive(packed)
	runtime.KeepAlive(x)
	runtime.KeepAlive(out)
	if result != 1 {
		return nil, errors.New("low-bit v8 MatVec rejected its input or failed")
	}
	return out, nil
}
