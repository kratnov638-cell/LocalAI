// Package ssmavx2 contains an isolated, bitwise-order-preserving SSM head
// update experiment. It is not wired into the production Qwen3.5 path.
package ssmavx2

import "fmt"

// avx2KernelValidated remains false until the Windows assembly path passes
// bitwise parity on real Go ABI calls. The current diagnostic assembly has
// reproduced an access violation and must never be dispatched by UpdateHead.
const avx2KernelValidated = false

// UpdateHead updates one head in place. state and core must each contain
// keyDim*valueDim values; predicted and delta must each contain valueDim
// values. qv and kv contain keyDim values, and v contains valueDim values.
//
// The arithmetic order matches qwen35UpdateSSMHeadRange: i is visited in
// ascending order, each j lane accumulates predicted in that order, and the
// state/core update is performed in ascending i order. factor and beta are
// already-computed per-head scalars.
func UpdateHead(state, core, predicted, delta, qv, kv, v []float32, keyDim, valueDim int, factor, beta float32) error {
	if keyDim < 0 || valueDim < 0 {
		return fmt.Errorf("ssmavx2: negative dimensions keyDim=%d valueDim=%d", keyDim, valueDim)
	}
	if keyDim != 0 && valueDim > int(^uint(0)>>1)/keyDim {
		return fmt.Errorf("ssmavx2: dimensions overflow")
	}
	stateLen := keyDim * valueDim
	if len(state) < stateLen || len(core) < valueDim || len(predicted) < valueDim || len(delta) < valueDim || len(qv) < keyDim || len(kv) < keyDim || len(v) < valueDim {
		return fmt.Errorf("ssmavx2: short input slice for keyDim=%d valueDim=%d", keyDim, valueDim)
	}
	if keyDim == 0 || valueDim == 0 {
		return nil
	}
	if avx2KernelValidated && hasAVX2() && valueDim >= 8 {
		clear(predicted[:valueDim])
		updateAVX2(&state[0], &core[0], &predicted[0], &delta[0], &qv[0], &kv[0], &v[0], keyDim, valueDim, factor, beta)
		return nil
	}
	updateScalar(state, core, predicted, delta, qv, kv, v, keyDim, valueDim, factor, beta)
	return nil
}

func updateScalar(state, core, predicted, delta, qv, kv, v []float32, keyDim, valueDim int, factor, beta float32) {
	clear(predicted[:valueDim])
	for i := 0; i < keyDim; i++ {
		off := i * valueDim
		kval := kv[i]
		for j := 0; j < valueDim; j++ {
			decayed := state[off+j] * factor
			state[off+j] = decayed
			predicted[j] += decayed * kval
		}
	}
	for j := 0; j < valueDim; j++ {
		delta[j] = (v[j] - predicted[j]) * beta
	}
	for i := 0; i < keyDim; i++ {
		off := i * valueDim
		kval, qval := kv[i], qv[i]
		for j := 0; j < valueDim; j++ {
			state[off+j] += kval * delta[j]
			core[j] += state[off+j] * qval
		}
	}
}
