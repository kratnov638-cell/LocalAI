package model

import (
	"math"
	"testing"
)

func TestRopeTableMatchesDirectCoefficients(t *testing.T) {
	frequencies := []float64{1, 0.1, 0.01, 0.001}
	const divisor = 2.5
	got := newRopeTable(17, frequencies, divisor)
	if got == nil {
		t.Fatal("expected a cached RoPE table")
	}
	for position := 0; position < 17; position++ {
		for i, inv := range frequencies {
			angle := float64(position) * inv / divisor
			wantCos := float32(math.Cos(angle))
			wantSin := float32(math.Sin(angle))
			cos, sin, ok := got.coefficients(position, i)
			if !ok || cos != wantCos || sin != wantSin {
				t.Fatalf("position=%d index=%d got=(%g,%g,%t) want=(%g,%g)", position, i, cos, sin, ok, wantCos, wantSin)
			}
		}
	}
}

func TestRopeTableBoundsMemoryAndPositions(t *testing.T) {
	if got := newRopeTable(1<<20, make([]float64, 128), 1); got != nil {
		t.Fatal("oversized RoPE table should use the bounded on-demand fallback")
	}
	got := newRopeTable(2, []float64{1, 0.5}, 1)
	if got == nil {
		t.Fatal("expected a small RoPE table")
	}
	if _, _, ok := got.coefficients(-1, 0); ok {
		t.Fatal("negative position unexpectedly accepted")
	}
	if _, _, ok := got.coefficients(0, 2); ok {
		t.Fatal("out-of-range frequency unexpectedly accepted")
	}
	if _, _, ok := got.coefficients(2, 0); ok {
		t.Fatal("out-of-range position unexpectedly accepted")
	}
}

func TestDenseRoPECachedMatchesOriginalFormulas(t *testing.T) {
	for _, scaling := range []string{"none", "linear", "llama3"} {
		d := &Dense{Arch: "llama", HeadDim: 128, RopeDim: 64, RopeBase: 500000, RopeScaling: scaling, RopeFactor: 2, RopeOriginal: 8192, RopeLow: 1, RopeHigh: 4}
		half := d.RopeDim / 2
		inverse := make([]float64, half)
		for i := range inverse {
			inv := 1 / math.Pow(d.RopeBase, float64(i)/float64(half))
			if scaling == "llama3" && d.RopeFactor > 1 {
				wl := 2 * math.Pi / math.Max(inv, 1e-12)
				low := d.RopeOriginal / math.Max(d.RopeLow, 1e-6)
				high := d.RopeOriginal / math.Max(d.RopeHigh, 1e-6)
				smooth := (d.RopeOriginal/math.Max(wl, 1e-12) - d.RopeLow) / math.Max(d.RopeHigh-d.RopeLow, 1e-6)
				interp := (1-smooth)*(inv/d.RopeFactor) + smooth*inv
				if wl > low {
					inv /= d.RopeFactor
				} else if wl >= high {
					inv = interp
				}
			}
			inverse[i] = inv
		}
		divisor := 1.0
		if scaling == "linear" {
			divisor = d.RopeFactor
		}
		d.ropeCoefficients = newRopeTable(64, inverse, divisor)
		for _, arch := range []string{"llama", "qwen3"} {
			d.Arch = arch
			got, want := make([]float32, d.HeadDim), make([]float32, d.HeadDim)
			for i := range got {
				got[i] = float32(i%17-8) / 7
				want[i] = got[i]
			}
			const position = 37
			for i := 0; i < half; i++ {
				inv := 1 / math.Pow(d.RopeBase, float64(i)/float64(half))
				if scaling == "llama3" && d.RopeFactor > 1 {
					wl := 2 * math.Pi / math.Max(inv, 1e-12)
					low := d.RopeOriginal / math.Max(d.RopeLow, 1e-6)
					high := d.RopeOriginal / math.Max(d.RopeHigh, 1e-6)
					smooth := (d.RopeOriginal/math.Max(wl, 1e-12) - d.RopeLow) / math.Max(d.RopeHigh-d.RopeLow, 1e-6)
					interp := (1-smooth)*(inv/d.RopeFactor) + smooth*inv
					if wl > low {
						inv /= d.RopeFactor
					} else if wl >= high {
						inv = interp
					}
				}
				angle := float64(position) * inv
				if scaling == "linear" {
					angle /= d.RopeFactor
				}
				c, s := float32(math.Cos(angle)), float32(math.Sin(angle))
				if arch == "llama" {
					a, b := want[2*i], want[2*i+1]
					want[2*i], want[2*i+1] = a*c-b*s, a*s+b*c
				} else {
					a, b := want[i], want[i+half]
					want[i], want[i+half] = a*c-b*s, a*s+b*c
				}
			}
			d.applyRopeHead(got, position)
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("scaling=%s arch=%s index=%d got=%g want=%g", scaling, arch, i, got[i], want[i])
				}
			}
		}
	}
}

func TestQwen35AndZayaRoPECachedMatchOriginal(t *testing.T) {
	const position = 123
	for _, base := range []float64{10_000_000, 5_000_000} {
		const ropeDim = 64
		half := ropeDim / 2
		inverse := make([]float64, half)
		for i := range inverse {
			inverse[i] = 1 / math.Pow(base, float64(i)/float64(half))
		}
		cache := newRopeTable(256, inverse, 1)
		got, want := make([]float32, 128), make([]float32, 128)
		for i := range got {
			got[i] = float32(i%23-11) / 9
			want[i] = got[i]
		}
		for i := 0; i < half; i++ {
			a := float64(position) / math.Pow(base, float64(i)/float64(half))
			c, s := float32(math.Cos(a)), float32(math.Sin(a))
			l, r := want[i], want[i+half]
			want[i], want[i+half] = l*c-r*s, l*s+r*c
		}
		if base == 10_000_000 {
			(&Qwen35{RopeDim: ropeDim, RopeBase: base, ropeCoefficients: cache}).rope(got, position)
		} else {
			(&Zaya{RopeDim: ropeDim, RopeBase: base, ropeCoefficients: cache}).rope(got, position)
		}
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("base=%g index=%d got=%g want=%g", base, i, got[i], want[i])
			}
		}
	}
}

func TestQwen35NormInPlaceMatchesAllocatingNorm(t *testing.T) {
	model := &Qwen35{Epsilon: 1e-6}
	for _, n := range []int{1, 8, 64, 128, 4096} {
		x := make([]float32, n)
		w := make([]float32, n)
		for i := range x {
			x[i] = float32((i%31)-15) / 13
			w[i] = float32((i%17)+1) / 19
		}
		want, err := model.norm(append([]float32(nil), x...), w)
		if err != nil {
			t.Fatal(err)
		}
		got := append([]float32(nil), x...)
		if err := model.normInPlace(got, w); err != nil {
			t.Fatal(err)
		}
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("width=%d index=%d got=%g want=%g", n, i, got[i], want[i])
			}
		}
	}
}

func BenchmarkRopeCoefficientsCached(b *testing.B) {
	freq := make([]float64, 64)
	for i := range freq {
		freq[i] = 1 / math.Pow(10000, float64(i)/64)
	}
	table := newRopeTable(2048, freq, 1)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		position := i % 2048
		for j := 0; j < len(freq); j++ {
			_, _, _ = table.coefficients(position, j)
		}
	}
}

func BenchmarkRopeCoefficientsDirect(b *testing.B) {
	freq := make([]float64, 64)
	for i := range freq {
		freq[i] = 1 / math.Pow(10000, float64(i)/64)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		position := i % 2048
		for _, inv := range freq {
			angle := float64(position) * inv
			_ = float32(math.Cos(angle))
			_ = float32(math.Sin(angle))
		}
	}
}
