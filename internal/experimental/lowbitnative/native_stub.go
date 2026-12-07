//go:build !windows || !amd64

package lowbitnative

import (
	"errors"

	"localai/internal/experimental/lowbit"
)

var errUnavailable = errors.New("experimental low-bit v8 native DLL is available only on Windows amd64")

func Status() error      { return errUnavailable }
func ABIVersion() uint32 { return 0 }
func MatVec([]byte, int, int, []float32, bool, lowbit.ActivationMode, int) ([]float32, error) {
	return nil, errUnavailable
}
func MatVecQ8Q15([]byte, int, int, []float32, int) ([]float32, error) {
	return nil, errUnavailable
}
func MatVecQ4KQ15([]byte, int, int, []float32, int) ([]float32, error) {
	return nil, errUnavailable
}
func MatMulManyInto([]byte, []float32, int, int, int, uint32, int, bool, []float32, []float32) (bool, error) {
	return false, errUnavailable
}
