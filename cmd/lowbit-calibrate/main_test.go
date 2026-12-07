package main

import (
	"math"
	"testing"

	"localai/internal/experimental/lowbit"
)

func TestAffineMatVecGroupedUsesSelectedActivationGroups(t *testing.T) {
	for _, mode := range []lowbit.ActivationMode{lowbit.ActivationQ8Group32, lowbit.ActivationQ15Group16} {
		const cols = 64
		x := make([]float32, cols)
		w := make([]float32, cols)
		for i := range x {
			x[i] = float32(math.Sin(float64(i)*0.31) * 1.7)
			w[i] = float32(0.25 + float64(i%7)*0.125)
		}
		q, scales, group := quantizedActivation(x, mode)
		if group != 32 && mode == lowbit.ActivationQ8Group32 {
			t.Fatalf("Q8 group size = %d, want 32", group)
		}
		if group != 16 && mode == lowbit.ActivationQ15Group16 {
			t.Fatalf("Q15 group size = %d, want 16", group)
		}
		var want float64
		for start, g := 0, 0; start < cols; start, g = start+group, g+1 {
			var dot float64
			for i := 0; i < group; i++ {
				dot += float64(w[start+i]) * float64(q[start+i])
			}
			want += dot * float64(scales[g])
		}
		got := affineMatVecGrouped(w, 1, cols, x, mode)[0]
		if math.Abs(float64(got)-want) > 2e-6*math.Max(1, math.Abs(want)) {
			t.Fatalf("mode %d grouped output = %.9g, want %.9g", mode, got, want)
		}
	}
}
