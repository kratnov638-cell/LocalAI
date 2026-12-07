package ssmavx2

import (
	"fmt"
	"math"
	"testing"
	"unsafe"
)

var zzArgs [10]uintptr
var zzR8 uintptr

func DebugZZFrameArgOffsets(t *testing.T) {
	state, core, pred, delta := make([]float32, 1), make([]float32, 1), make([]float32, 1), make([]float32, 1)
	q, k, v := make([]float32, 1), make([]float32, 1), make([]float32, 1)
	probeArgsFrame(&state[0], &core[0], &pred[0], &delta[0], &q[0], &k[0], &v[0], 0x12345678, 0x23456789, 0.75, -0.125)
	want := []uintptr{uintptr(unsafe.Pointer(&state[0])), uintptr(unsafe.Pointer(&core[0])), uintptr(unsafe.Pointer(&pred[0])), uintptr(unsafe.Pointer(&delta[0])), uintptr(unsafe.Pointer(&q[0])), uintptr(unsafe.Pointer(&k[0])), uintptr(unsafe.Pointer(&v[0])), 0x12345678, 0x23456789, 0}
	for i := 0; i < 9; i++ {
		if zzArgs[i] != want[i] {
			t.Fatalf("arg[%d]=%#x want %#x", i, zzArgs[i], want[i])
		}
	}
	probeR8Frame(&state[0], &core[0], &pred[0], &delta[0], &q[0], &k[0], &v[0], 0x12345678, 0x23456789, 0.75, -0.125)
	if zzR8 != uintptr(unsafe.Pointer(&v[0])) {
		t.Fatalf("R8 arg=%#x want v=%#x", zzR8, uintptr(unsafe.Pointer(&v[0])))
	}
	if math.Float32frombits(uint32(zzArgs[9])) != 0 {
		t.Logf("factor/beta raw: %#x %#x", zzArgs[9], zzArgs[9]>>32)
	}
}

func DebugZZPhase2Only(t *testing.T) {
	if !hasAVX2() {
		t.Skip()
	}
	state := make([]float32, 8)
	core := make([]float32, 8)
	pred := make([]float32, 8)
	delta := make([]float32, 8)
	q := make([]float32, 1)
	k := make([]float32, 1)
	v := make([]float32, 8)
	testHeapSink, testHeapCore, testHeapV, testHeapPredicted = delta, core, v, pred
	t.Log("before phase2-only keyDim=0")
	t.Logf("state=%p core=%p pred=%p delta=%p q=%p k=%p v=%p", &state[0], &core[0], &pred[0], &delta[0], &q[0], &k[0], &v[0])
	updateAVX2(&state[0], &core[0], &pred[0], &delta[0], &q[0], &k[0], &v[0], 0, 8, 1, 1)
	t.Log("after phase2-only keyDim=0")
}

func DebugZZDeltaInstructionProbes(t *testing.T) {
	if !hasAVX2() {
		t.Skip()
	}
	v := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	p := []float32{0, 0, 0, 0, 0, 0, 0, 0}
	for _, name := range []string{"math", "low-store", "high-store"} {
		t.Run(name, func(t *testing.T) {
			dst := make([]float32, 8)
			t.Log("before", name)
			switch name {
			case "math":
				probeDeltaMath(&dst[0], &v[0], &p[0])
			case "low-store":
				probeDeltaLowStore(&dst[0], &v[0], &p[0])
			case "high-store":
				probeDeltaHighStore(&dst[0], &v[0], &p[0])
			}
			t.Log("after", name, dst)
		})
	}
}

func DebugZZPhase2Dimensions(t *testing.T) {
	if !hasAVX2() {
		t.Skip()
	}
	for _, n := range []int{1, 7, 8, 9, 15, 16, 17} {
		t.Run(fmt.Sprintf("v%d", n), func(t *testing.T) {
			state, core, pred, delta := make([]float32, n, 64), make([]float32, n, 64), make([]float32, n, 64), make([]float32, n, 64)
			q, k, v := make([]float32, 1), make([]float32, 1), make([]float32, n, 64)
			for i := range v {
				v[i] = float32(i + 1)
			}
			t.Log("before", n)
			updateAVX2(&state[0], &core[0], &pred[0], &delta[0], &q[0], &k[0], &v[0], 0, n, 1, 1)
			t.Log("after", n, delta)
		})
	}
}
