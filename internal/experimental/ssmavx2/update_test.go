package ssmavx2

import (
	"fmt"
	"math"
	"math/rand"
	"runtime/debug"
	"testing"
	"unsafe"
)

var testHeapSink []float32
var testHeapCore []float32
var testHeapV []float32
var testHeapPredicted []float32

func referenceHead(state, core, predicted, delta, qv, kv, v []float32, keyDim, valueDim int, factor, beta float32) {
	clear(predicted)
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

func assertBitsEqual(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s length: got %d want %d", name, len(got), len(want))
	}
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s[%d]: got %08x (%g), want %08x (%g)", name, i,
				math.Float32bits(got[i]), got[i], math.Float32bits(want[i]), want[i])
		}
	}
}

func edgeValues() []float32 {
	return []float32{
		0, math.Float32frombits(0x80000000), math.Float32frombits(1), -math.Float32frombits(1),
		math.Float32frombits(0x007fffff), -math.Float32frombits(0x007fffff),
		math.Float32frombits(0x00800000), -math.Float32frombits(0x00800000),
		1, -1, 0.5, -0.5, 1e-20, -1e-20, 1e20, -1e20,
		math.Float32frombits(0x7f7fffff), -math.Float32frombits(0x7f7fffff),
	}
}

func TestUpdateHeadBitwiseParity(t *testing.T) {
	if !hasAVX2() || !avx2KernelValidated {
		t.Skip("AVX2 assembly is not validated; portable fallback remains covered by scalar reference")
	}
	avx2Probe()
	rng := rand.New(rand.NewSource(0x53534d))
	patterns := edgeValues()
	for _, dims := range [][2]int{{1, 1}, {3, 7}, {7, 8}, {8, 9}, {17, 15}, {32, 16}, {64, 31}, {64, 32}, {64, 41}, {128, 64}, {128, 128}} {
		keyDim, valueDim := dims[0], dims[1]
		t.Run(testName(keyDim, valueDim), func(t *testing.T) {
			const heads = 3
			stateN := heads * keyDim * valueDim
			coreN := heads * valueDim
			stateAVX, stateRef := make([]float32, stateN), make([]float32, stateN)
			coreAVX, coreRef := make([]float32, coreN), make([]float32, coreN)
			qv, kv := make([]float32, heads*keyDim), make([]float32, heads*keyDim)
			v := make([]float32, coreN)
			predAVX, predRef := make([]float32, heads*valueDim), make([]float32, heads*valueDim)
			deltaAVX, deltaRef := make([]float32, heads*valueDim), make([]float32, heads*valueDim)
			for i := range stateAVX {
				stateAVX[i] = randomEdgeFloat(rng, patterns)
			}
			for i := range coreAVX {
				coreAVX[i] = randomEdgeFloat(rng, patterns)
			}
			for i := range qv {
				qv[i] = randomEdgeFloat(rng, patterns)
				kv[i] = randomEdgeFloat(rng, patterns)
			}
			for i := range v {
				v[i] = randomEdgeFloat(rng, patterns)
			}
			copy(stateRef, stateAVX)
			copy(coreRef, coreAVX)
			for step := 0; step < 128; step++ {
				for h := 0; h < heads; h++ {
					sb, cb := h*keyDim*valueDim, h*valueDim
					qb, vb := h*keyDim, h*valueDim
					factor := []float32{0.999, 0.75, 0.5, 1, -0.25}[step%5]
					beta := []float32{0.125, -0.5, 1, math.Float32frombits(1), math.Float32frombits(0x80000000)}[step%5]
					if err := UpdateHead(stateAVX[sb:sb+keyDim*valueDim], coreAVX[cb:cb+valueDim], predAVX[cb:cb+valueDim], deltaAVX[cb:cb+valueDim], qv[qb:qb+keyDim], kv[qb:qb+keyDim], v[vb:vb+valueDim], keyDim, valueDim, factor, beta); err != nil {
						t.Fatal(err)
					}
					if step == 0 && h == 0 {
						t.Logf("debug delta base=%x j=%x expected=%x", *(*uint64)(unsafe.Pointer(&predAVX[0])), *(*uint64)(unsafe.Pointer(&predAVX[2])), uintptr(unsafe.Pointer(&deltaAVX[0])))
					}
					referenceHead(stateRef[sb:sb+keyDim*valueDim], coreRef[cb:cb+valueDim], predRef[cb:cb+valueDim], deltaRef[cb:cb+valueDim], qv[qb:qb+keyDim], kv[qb:qb+keyDim], v[vb:vb+valueDim], keyDim, valueDim, factor, beta)
				}
				assertBitsEqual(t, "state", stateAVX, stateRef)
				assertBitsEqual(t, "core", coreAVX, coreRef)
				assertBitsEqual(t, "predicted", predAVX, predRef)
				assertBitsEqual(t, "delta", deltaAVX, deltaRef)
			}
		})
	}
}

func TestUpdateHeadPortableFallback(t *testing.T) {
	const keyDim, valueDim = 5, 7 // deliberately below one AVX2 vector
	state, stateRef := make([]float32, keyDim*valueDim), make([]float32, keyDim*valueDim)
	core, coreRef := make([]float32, valueDim), make([]float32, valueDim)
	qv, kv, v := make([]float32, keyDim), make([]float32, keyDim), make([]float32, valueDim)
	predicted, predictedRef := make([]float32, valueDim), make([]float32, valueDim)
	delta, deltaRef := make([]float32, valueDim), make([]float32, valueDim)
	for i := range state {
		state[i] = float32(i%9-4) * 0.125
	}
	for i := range qv {
		qv[i], kv[i] = float32(i+1)*0.25, float32(i-2)*0.125
	}
	for i := range v {
		v[i] = float32(i-3) * 0.5
	}
	copy(stateRef, state)
	copy(coreRef, core)
	for step := 0; step < 128; step++ {
		factor := []float32{0.999, 0.75, 1, 0.5}[step%4]
		beta := []float32{0.125, -0.5, 1, math.Float32frombits(0x80000000)}[step%4]
		if err := UpdateHead(state, core, predicted, delta, qv, kv, v, keyDim, valueDim, factor, beta); err != nil {
			t.Fatal(err)
		}
		referenceHead(stateRef, coreRef, predictedRef, deltaRef, qv, kv, v, keyDim, valueDim, factor, beta)
		assertBitsEqual(t, "state", state, stateRef)
		assertBitsEqual(t, "core", core, coreRef)
		assertBitsEqual(t, "predicted", predicted, predictedRef)
		assertBitsEqual(t, "delta", delta, deltaRef)
	}
}

func TestUpdateHeadAVX2ModerateFinite(t *testing.T) {
	debug.SetPanicOnFault(true)
	if !hasAVX2() || !avx2KernelValidated {
		t.Skip("AVX2 assembly is not validated")
	}
	const keyDim, valueDim = 3, 8
	state, stateRef := make([]float32, keyDim*valueDim), make([]float32, keyDim*valueDim)
	core, coreRef := make([]float32, valueDim), make([]float32, valueDim)
	qv, kv := []float32{0.1, -0.2, 0.3}, []float32{0.4, -0.5, 0.6}
	v := []float32{0.7, -0.8, 0.9, -1, 1.1, -1.2, 1.3, -1.4}
	predicted, predictedRef := make([]float32, valueDim), make([]float32, valueDim)
	delta, deltaRef := make([]float32, valueDim), make([]float32, valueDim)
	testHeapSink = delta // force a heap-backed destination for the assembly store probe
	testHeapCore = core
	testHeapV = v
	testHeapPredicted = predicted
	probeMul(&delta[0])
	defer func() { testHeapSink, testHeapCore, testHeapV, testHeapPredicted = nil, nil, nil, nil }()
	for i := range state {
		state[i] = float32(i-10) * 0.03125
	}
	copy(stateRef, state)
	for step := 0; step < 128; step++ {
		if err := UpdateHead(state, core, predicted, delta, qv, kv, v, keyDim, valueDim, 0.999, 0.125); err != nil {
			t.Fatal(err)
		}
		referenceHead(stateRef, coreRef, predictedRef, deltaRef, qv, kv, v, keyDim, valueDim, 0.999, 0.125)
		assertBitsEqual(t, "state", state, stateRef)
		assertBitsEqual(t, "core", core, coreRef)
		assertBitsEqual(t, "predicted", predicted, predictedRef)
		assertBitsEqual(t, "delta", delta, deltaRef)
	}
}

func TestAssemblyABIProbe(t *testing.T) {
	state, core, predicted, delta := make([]float32, 1), make([]float32, 1), make([]float32, 1), make([]float32, 1)
	qv, kv, v := make([]float32, 1), make([]float32, 1), make([]float32, 1)
	probeArgs(&state[0], &core[0], &predicted[0], &delta[0], &qv[0], &kv[0], &v[0], 0x12345678, 0x23456789, 0.75, -0.125)
	if state[0] != 0.75 || math.Float32bits(core[0]) != 0x12345678 || math.Float32bits(predicted[0]) != 0x23456789 || delta[0] != -0.125 {
		t.Fatalf("ABI probe mismatch: state=%g core=%08x predicted=%08x delta=%g", state[0], math.Float32bits(core[0]), math.Float32bits(predicted[0]), delta[0])
	}
	if hasAVX2() {
		avx2Probe()
		store := make([]float32, 8)
		probeStore(&store[0])
		probeStoreCX(&store[0])
		probeMul(&store[0])
		for i, value := range store {
			if value != 0 {
				t.Fatalf("AVX2 store probe[%d]=%g, want 0", i, value)
			}
		}
	}
}

func TestUpdateHeadCancellationAndSubnormalLanes(t *testing.T) {
	if !hasAVX2() || !avx2KernelValidated {
		t.Skip("AVX2 assembly is not validated")
	}
	const keyDim, valueDim = 4, 9 // includes one AVX2 vector and a scalar tail
	stateAVX, stateRef := make([]float32, keyDim*valueDim), make([]float32, keyDim*valueDim)
	coreAVX, coreRef := make([]float32, valueDim), make([]float32, valueDim)
	qv := []float32{1, -1, 0.5, -0.5}
	kv := []float32{1, 1, 1, 1}
	v := make([]float32, valueDim)
	predAVX, predRef := make([]float32, valueDim), make([]float32, valueDim)
	deltaAVX, deltaRef := make([]float32, valueDim), make([]float32, valueDim)
	minSub := math.Float32frombits(1)
	maxSub := math.Float32frombits(0x007fffff)
	for i := 0; i < keyDim; i++ {
		row := stateAVX[i*valueDim : (i+1)*valueDim]
		row[0] = []float32{1e20, 1, -1e20, 1}[i] // ordered cancellation must leave +1
		row[1] = []float32{minSub, -minSub, maxSub, -maxSub}[i]
		row[2] = []float32{0, math.Float32frombits(0x80000000), minSub, -minSub}[i]
		for j := 3; j < valueDim; j++ {
			row[j] = float32((i+1)*(j-4)) * 0.125
		}
	}
	copy(stateRef, stateAVX)
	for step := 0; step < 128; step++ {
		factor := []float32{1, 0.999, 0.5, -0.25}[step%4]
		beta := []float32{1, 0.125, -0.5, math.Float32frombits(1)}[step%4]
		if err := UpdateHead(stateAVX, coreAVX, predAVX, deltaAVX, qv, kv, v, keyDim, valueDim, factor, beta); err != nil {
			t.Fatal(err)
		}
		referenceHead(stateRef, coreRef, predRef, deltaRef, qv, kv, v, keyDim, valueDim, factor, beta)
		assertBitsEqual(t, "state", stateAVX, stateRef)
		assertBitsEqual(t, "core", coreAVX, coreRef)
		assertBitsEqual(t, "predicted", predAVX, predRef)
		assertBitsEqual(t, "delta", deltaAVX, deltaRef)
		if step == 0 && math.Float32bits(predAVX[0]) != math.Float32bits(1) {
			t.Fatalf("ordered cancellation result: got %08x (%g), want +1", math.Float32bits(predAVX[0]), predAVX[0])
		}
	}
}

func randomEdgeFloat(rng *rand.Rand, patterns []float32) float32 {
	if rng.Intn(3) == 0 {
		return patterns[rng.Intn(len(patterns))]
	}
	return float32(rng.NormFloat64() * []float64{1e-20, 1, 1e10}[rng.Intn(3)])
}

func testName(keyDim, valueDim int) string {
	return fmt.Sprintf("k%d_v%d", keyDim, valueDim)
}

func TestUpdateHeadRejectsShortSlices(t *testing.T) {
	if err := UpdateHead(make([]float32, 3), make([]float32, 2), make([]float32, 2), make([]float32, 2), make([]float32, 2), make([]float32, 2), make([]float32, 2), 2, 2, 1, 1); err == nil {
		t.Fatal("expected short state error")
	}
}

func BenchmarkUpdateHead(b *testing.B) {
	if !hasAVX2() {
		b.Skip("AVX2 is not available")
	}
	const keyDim, valueDim = 128, 128
	stateN := keyDim * valueDim
	initialState := make([]float32, stateN)
	initialCore := make([]float32, valueDim)
	qv, kv, v := make([]float32, keyDim), make([]float32, keyDim), make([]float32, valueDim)
	for i := range initialState {
		initialState[i] = float32((i%31)-15) * 0.001
	}
	for i := range qv {
		qv[i], kv[i] = float32(i%7)*0.01, float32(i%11)*0.01
	}
	for i := range v {
		v[i] = float32(i%13) * 0.01
	}

	for _, mode := range []string{"scalar", "avx2"} {
		b.Run(mode, func(b *testing.B) {
			state, core := make([]float32, stateN), make([]float32, valueDim)
			predicted, delta := make([]float32, valueDim), make([]float32, valueDim)
			b.ReportAllocs()
			for n := 0; n < b.N; n++ {
				b.StopTimer()
				copy(state, initialState)
				copy(core, initialCore)
				b.StartTimer()
				if mode == "scalar" {
					updateScalar(state, core, predicted, delta, qv, kv, v, keyDim, valueDim, 0.999, 0.125)
				} else {
					if err := UpdateHead(state, core, predicted, delta, qv, kv, v, keyDim, valueDim, 0.999, 0.125); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}
