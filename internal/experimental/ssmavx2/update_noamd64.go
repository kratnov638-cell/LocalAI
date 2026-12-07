//go:build !amd64

package ssmavx2

func hasAVX2() bool { return false }

func updateAVX2(state, core, predicted, delta, qv, kv, v *float32, keyDim, valueDim int, factor, beta float32) {
	panic("ssmavx2: AVX2 entry point is unavailable on non-amd64")
}

// The assembly probes are referenced by architecture-independent tests. Keep
// matching stubs so those test files compile on non-amd64 targets; AVX2-only
// tests skip before calling them when hasAVX2 is false.
func avx2Probe() {}

func probeArgs(state, core, predicted, delta, qv, kv, v *float32, keyDim, valueDim int, factor, beta float32) {
	*state = factor
	*core = float32(keyDim)
	*predicted = float32(valueDim)
	*delta = beta
}

func probeStore(dst *float32)   {}
func probeStoreCX(dst *float32) {}
func probeMul(dst *float32)     {}
