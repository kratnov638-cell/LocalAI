//go:build !windows || !amd64

// Package nativequant provides a no-op fallback on platforms without the
// project's Windows x64 native DLL.
package nativequant

import "errors"

func Status() error { return errors.New("native backend is supported only on Windows x64") }

func NativeMaxThreads() int                                      { return 1 }
func NativeDLLVersion() string                                   { return "unavailable" }
func NativeKernelBuild() string                                  { return "unavailable" }
func NativeDLLPath() string                                      { return "" }
func NativeAffinityFailures() uint32                             { return 0 }
func NativeAffinityStats() (attempted, succeeded, failed uint32) { return 0, 0, 0 }
func NativeProcessorGroups() uint32                              { return 0 }
func NativeWorkers(requested int) int                            { return 1 }
func NativePoolWorkerCounts() (matvec, matmul uint32)            { return 0, 0 }

func MatVec(raw []byte, x []float32, rows, cols int, typ uint32, threads int) ([]float32, bool, error) {
	return nil, false, nil
}

func MatVecInto(raw []byte, x, dst []float32, rows, cols int, typ uint32, threads int) (bool, error) {
	return false, nil
}

func MatVecManyInto(raw []byte, vectors []float32, rows, cols, tokens int, typ uint32,
	threads int, nativeOut, dst []float32) (bool, error) {
	return false, nil
}

func MatMul(raw []byte, x []float32, rows, cols, tokens int, typ uint32, threads int) ([]float32, bool, error) {
	return nil, false, nil
}

func MatMulInto(raw []byte, x []float32, rows, cols, tokens int, typ uint32, threads int, nativeOut, dst []float32) (bool, error) {
	return false, nil
}
