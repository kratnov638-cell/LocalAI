//go:build !windows || !amd64

// Package nativequant provides a no-op fallback on platforms without the
// project's Windows x64 native DLL.
package nativequant

import "errors"

func Status() error { return errors.New("native backend is supported only on Windows x64") }

func MatVec(raw []byte, x []float32, rows, cols int, typ uint32, threads int) ([]float32, bool, error) {
	return nil, false, nil
}

func MatMul(raw []byte, x []float32, rows, cols, tokens int, typ uint32, threads int) ([]float32, bool, error) {
	return nil, false, nil
}
