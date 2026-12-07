//go:build windows && amd64

package ssmnative

import (
	"math"
	"math/rand"
	"os"
	"testing"
)

func scalarUpdateRange(state, qv, kv, v, beta, factors, core, predicted, delta []float32,
	headStart, headEnd, keyDim, valueDim int) {
	for h := headStart; h < headEnd; h++ {
		base := h * keyDim * valueDim
		factor := factors[h-headStart]
		clear(predicted[:valueDim])
		for i := 0; i < keyDim; i++ {
			off := base + i*valueDim
			kval := kv[h*keyDim+i]
			for j := 0; j < valueDim; j++ {
				decayed := state[off+j] * factor
				state[off+j] = decayed
				predicted[j] += decayed * kval
			}
		}
		for j := 0; j < valueDim; j++ {
			delta[j] = (v[h*valueDim+j] - predicted[j]) * beta[h]
		}
		for i := 0; i < keyDim; i++ {
			off := base + i*valueDim
			kval, qval := kv[h*keyDim+i], qv[h*keyDim+i]
			for j := 0; j < valueDim; j++ {
				state[off+j] += kval * delta[j]
				core[h*valueDim+j] += state[off+j] * qval
			}
		}
	}
}

func assertBitsEqual(t *testing.T, name string, want, got []float32) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s length mismatch: want=%d got=%d", name, len(want), len(got))
	}
	for i := range want {
		if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
			t.Fatalf("%s[%d] differs: want=%g (%08x) got=%g (%08x)", name, i, want[i], math.Float32bits(want[i]), got[i], math.Float32bits(got[i]))
		}
	}
}

func requireCandidate(t *testing.T) {
	t.Helper()
	if os.Getenv("LOCALAI_QWEN38_V8_DLL") == "" {
		t.Skip("set LOCALAI_QWEN38_V8_DLL to the isolated ABI v8 candidate DLL")
	}
	if err := Status(); err != nil {
		t.Fatal(err)
	}
}

func TestUpdateRangeMatchesScalarBitwise(t *testing.T) {
	requireCandidate(t)
	const heads, keyDim, valueDim = 32, 128, 128
	rng := rand.New(rand.NewSource(0x35_38_128))
	stateWant := make([]float32, heads*keyDim*valueDim)
	coreWant := make([]float32, heads*valueDim)
	qv := make([]float32, heads*keyDim)
	kv := make([]float32, heads*keyDim)
	v := make([]float32, heads*valueDim)
	beta := make([]float32, heads)
	factors := make([]float32, heads)
	for i := range stateWant {
		stateWant[i] = float32(rng.NormFloat64() * 0.08)
	}
	for i := range coreWant {
		coreWant[i] = float32(rng.NormFloat64() * 0.02)
	}
	stateGot := append([]float32(nil), stateWant...)
	coreGot := append([]float32(nil), coreWant...)
	predictedWant, deltaWant := make([]float32, valueDim), make([]float32, valueDim)
	predictedGot, deltaGot := make([]float32, valueDim), make([]float32, valueDim)
	for step := 0; step < 128; step++ {
		for i := range qv {
			qv[i] = float32(rng.NormFloat64() * 0.15)
			kv[i] = float32(rng.NormFloat64() * 0.15)
		}
		for i := range v {
			v[i] = float32(rng.NormFloat64() * 0.1)
		}
		for h := 0; h < heads; h++ {
			beta[h] = float32(0.01 + rng.Float64()*0.8)
			decay := -float64(rng.Float64() * 0.03)
			factors[h] = float32(math.Exp(decay))
		}
		scalarUpdateRange(stateWant, qv, kv, v, beta, factors, coreWant, predictedWant, deltaWant, 0, heads, keyDim, valueDim)
		if err := UpdateRange(stateGot, qv, kv, v, beta, factors, coreGot, predictedGot, deltaGot, heads, 0, heads, keyDim, valueDim); err != nil {
			t.Fatalf("native update step %d: %v", step, err)
		}
		assertBitsEqual(t, "state", stateWant, stateGot)
		assertBitsEqual(t, "core", coreWant, coreGot)
		assertBitsEqual(t, "predicted scratch", predictedWant, predictedGot)
		assertBitsEqual(t, "delta scratch", deltaWant, deltaGot)
	}
}

func TestUpdateRangeSupportsTailAndPartialHeads(t *testing.T) {
	requireCandidate(t)
	const heads, keyDim, valueDim = 7, 11, 13
	rng := rand.New(rand.NewSource(0x3513))
	stateWant := make([]float32, heads*keyDim*valueDim)
	coreWant := make([]float32, heads*valueDim)
	qv, kv := make([]float32, heads*keyDim), make([]float32, heads*keyDim)
	v, beta, factors := make([]float32, heads*valueDim), make([]float32, heads), make([]float32, 4)
	for i := range stateWant {
		stateWant[i] = float32(rng.NormFloat64())
	}
	for i := range coreWant {
		coreWant[i] = float32(rng.NormFloat64())
	}
	for i := range qv {
		qv[i] = float32(rng.NormFloat64())
		kv[i] = float32(rng.NormFloat64())
	}
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	for i := range beta {
		beta[i] = float32(rng.Float64())
	}
	for i := range factors {
		factors[i] = float32(0.8 + rng.Float64()*0.2)
	}
	stateGot, coreGot := append([]float32(nil), stateWant...), append([]float32(nil), coreWant...)
	predictedWant, deltaWant := make([]float32, valueDim), make([]float32, valueDim)
	predictedGot, deltaGot := make([]float32, valueDim), make([]float32, valueDim)
	const start, end = 2, 6
	scalarUpdateRange(stateWant, qv, kv, v, beta, factors, coreWant, predictedWant, deltaWant, start, end, keyDim, valueDim)
	if err := UpdateRange(stateGot, qv, kv, v, beta, factors, coreGot, predictedGot, deltaGot, heads, start, end, keyDim, valueDim); err != nil {
		t.Fatal(err)
	}
	assertBitsEqual(t, "partial state", stateWant, stateGot)
	assertBitsEqual(t, "partial core", coreWant, coreGot)
	assertBitsEqual(t, "partial predicted", predictedWant, predictedGot)
	assertBitsEqual(t, "partial delta", deltaWant, deltaGot)
}

func TestUpdateRangeRejectsInvalidArguments(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_V8_DLL") == "" {
		t.Skip("set LOCALAI_QWEN38_V8_DLL to the isolated ABI v8 candidate DLL")
	}
	const heads, keyDim, valueDim = 2, 8, 8
	state := make([]float32, heads*keyDim*valueDim)
	qv, kv := make([]float32, heads*keyDim), make([]float32, heads*keyDim)
	v, beta, factors := make([]float32, heads*valueDim), make([]float32, heads), make([]float32, 1)
	core, predicted, delta := make([]float32, heads*valueDim), make([]float32, valueDim), make([]float32, valueDim)
	if err := UpdateRange(state, qv, kv, v, beta, factors, core, predicted, delta, heads, 0, 2, keyDim, valueDim); err == nil {
		t.Fatal("accepted too-short factors")
	}
	if err := UpdateRange(state, qv, kv, v, beta, factors, core, predicted, delta, heads, -1, 1, keyDim, valueDim); err == nil {
		t.Fatal("accepted negative head start")
	}
	if err := UpdateRange(state, qv, kv, v, beta, factors, core, predicted, delta, heads, 0, 3, keyDim, valueDim); err == nil {
		t.Fatal("accepted head end beyond head count")
	}
}
