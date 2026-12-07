package lowbit

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

func TestBitplanePackingKnownPattern(t *testing.T) {
	w := make([]float32, 32)
	for i := range w {
		w[i] = float32((i % 7) - 3)
	}
	p, err := Encode(w)
	if err != nil {
		t.Fatal(err)
	}
	if len(p) != 14 {
		t.Fatalf("packed bytes=%d want 14", len(p))
	}
	got, err := Decode(p)
	if err != nil {
		t.Fatal(err)
	}
	for i := range w {
		if got[i] != w[i] {
			t.Fatalf("index %d got %g want %g", i, got[i], w[i])
		}
	}
}

func TestRoundTripAndEdgeCases(t *testing.T) {
	for _, src := range [][]float32{make([]float32, 32), func() []float32 {
		v := make([]float32, 64)
		for i := range v {
			v[i] = float32(math.Sin(float64(i)) * 2)
		}
		return v
	}(), func() []float32 { v := make([]float32, 32); v[0] = 1000; v[1] = -1000; v[2] = 0.0001; return v }()} {
		p, err := Encode(src)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Decode(p)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(src) {
			t.Fatal("length mismatch")
		}
		for i, v := range got {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("non-finite at %d", i)
			}
		}
	}
}

func TestAffineEqualRateRoundTrip(t *testing.T) {
	src := make([]float32, 128)
	for i := range src {
		src[i] = float32(math.Sin(float64(i)*0.19)*1.7 + 0.8)
	}
	p, err := EncodeAffine(src)
	if err != nil {
		t.Fatal(err)
	}
	if len(p) != 56 {
		t.Fatalf("affine bytes=%d want 56", len(p))
	}
	got, err := DecodeAffine(p)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(src) {
		t.Fatal("affine length mismatch")
	}
	for _, v := range got {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatal("non-finite affine output")
		}
	}
}

func TestAffine3_32PackingRoundTripAndEdges(t *testing.T) {
	packed := make([]byte, Affine3GroupBytes)
	binary.LittleEndian.PutUint16(packed, 0x3c00) // scale 1
	binary.LittleEndian.PutUint16(packed[2:], 0x0000)
	for i := 0; i < Affine3GroupSize; i++ {
		packBits(packed[4:16], i*3, 3, uint32(i%8))
	}
	decoded, err := DecodeAffine3_32(packed)
	if err != nil {
		t.Fatal(err)
	}
	for i, got := range decoded {
		if got != float32(i%8) {
			t.Fatalf("code %d decoded=%g", i, got)
		}
	}
	if len(packed) != 16 || len(packed)*8 != Affine3GroupSize*3+32 {
		t.Fatalf("unexpected layout bytes=%d", len(packed))
	}
	for _, value := range []float32{0, -2.5, 1.25} {
		src := make([]float32, Affine3GroupSize*3)
		for i := range src {
			src[i] = value
		}
		p, err := EncodeAffine3_32(src)
		if err != nil {
			t.Fatalf("constant %g: %v", value, err)
		}
		got, err := DecodeAffine3_32(p)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range got {
			if math.Abs(float64(v-value)) > 1e-3 {
				t.Fatalf("constant=%g index=%d decoded=%g", value, i, v)
			}
		}
	}
}

func TestAffine3_32DeterminismAndInvalidInputs(t *testing.T) {
	rng := rand.New(rand.NewSource(0xA332))
	src := make([]float32, Affine3GroupSize*17)
	for i := range src {
		src[i] = float32(rng.NormFloat64()*0.8 + 0.2*math.Sin(float64(i)*0.07))
	}
	a, err := EncodeAffine3_32(src)
	if err != nil {
		t.Fatal(err)
	}
	b, err := EncodeAffine3_32(src)
	if err != nil {
		t.Fatal(err)
	}
	if string(a) != string(b) {
		t.Fatal("Affine3_32 encoding is not deterministic")
	}
	if len(a) != len(src)/2 {
		t.Fatalf("packed=%d want=%d", len(a), len(src)/2)
	}
	if _, err := EncodeAffine3_32(make([]float32, 31)); err == nil {
		t.Fatal("accepted unaligned weights")
	}
	bad := make([]float32, 32)
	bad[9] = float32(math.NaN())
	if _, err := EncodeAffine3_32(bad); err == nil {
		t.Fatal("accepted NaN")
	}
	for _, value := range []float32{1e10, 1e-12} {
		v := make([]float32, 32)
		for i := range v {
			v[i] = value
		}
		if _, err := EncodeAffine3_32(v); err == nil {
			t.Fatalf("accepted unrepresentable constant %g", value)
		}
	}
	if _, err := DecodeAffine3_32(make([]byte, 15)); err == nil {
		t.Fatal("accepted malformed packed length")
	}
	for _, h := range []uint16{0, 0x7c00, 0xfc00, 0x7e00} {
		p := make([]byte, 16)
		binary.LittleEndian.PutUint16(p, h)
		binary.LittleEndian.PutUint16(p[2:], 0x3c00)
		if _, err := DecodeAffine3_32(p); err == nil {
			t.Fatalf("accepted invalid scale %04x", h)
		}
	}
	for _, h := range []uint16{0x7c00, 0xfc00, 0x7e00} {
		p := make([]byte, 16)
		binary.LittleEndian.PutUint16(p, 0x3c00)
		binary.LittleEndian.PutUint16(p[2:], h)
		if _, err := DecodeAffine3_32(p); err == nil {
			t.Fatalf("accepted invalid minimum %04x", h)
		}
	}
}

func TestAffine3_32MatVecQ8AndQ15(t *testing.T) {
	const rows, cols = 3, 64
	weights := make([]float32, rows*cols)
	x := make([]float32, cols)
	for i := range weights {
		weights[i] = float32(0.35 + 0.7*math.Sin(float64(i)*0.11) - 0.2*math.Cos(float64(i)*0.037))
	}
	for i := range x {
		x[i] = float32(1.2*math.Sin(float64(i)*0.19) + 0.3*math.Cos(float64(i)*0.031))
	}
	packed, err := EncodeAffine3_32(weights)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := DecodeAffine3_32(packed)
	if err != nil {
		t.Fatal(err)
	}
	for _, mode := range []ActivationMode{ActivationQ8Group32, ActivationQ15Group16} {
		got, err := MatVecAffine3_32(packed, rows, cols, x, mode)
		if err != nil {
			t.Fatal(err)
		}
		qx, scales, group, err := quantizeActivationForTest(x, mode)
		if err != nil {
			t.Fatal(err)
		}
		for row := 0; row < rows; row++ {
			var want float64
			for start, g := 0, 0; start < cols; start, g = start+group, g+1 {
				var dot float64
				for i := 0; i < group; i++ {
					dot += float64(decoded[row*cols+start+i]) * float64(qx[start+i])
				}
				want += dot * float64(scales[g])
			}
			if math.Abs(float64(got[row])-want) > 2e-4*math.Max(1, math.Abs(want)) {
				t.Fatalf("mode=%d row=%d got=%.9g want=%.9g", mode, row, got[row], want)
			}
		}
	}
	if _, err := MatVecAffine3_32(packed, rows, cols, x, ActivationMode(99)); err == nil {
		t.Fatal("accepted invalid activation mode")
	}
	x[0] = float32(math.NaN())
	if _, err := MatVecAffine3_32(packed, rows, cols, x, ActivationQ8Group32); err == nil {
		t.Fatal("accepted non-finite activation")
	}
}

func TestAffine4_64PackingRoundTripAndEdges(t *testing.T) {
	// Independent wire-format fixture: FP16 scale=0.5 at bytes [0:2],
	// FP16 minimum=-2 at [2:4], then low nibble is the even code index and
	// high nibble is the odd code index. Codes 0..15 repeat twice.
	fixture := [Affine4GroupBytes]byte{
		0x00, 0x38, 0x00, 0xc0,
		0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
		0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
		0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
		0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
	}
	decoded, err := DecodeAffine4_64(fixture[:])
	if err != nil {
		t.Fatal(err)
	}
	for i, got := range decoded {
		want := -2 + float32(i%16)*0.5
		if got != want {
			t.Fatalf("fixture code %d decoded=%g want=%g", i, got, want)
		}
	}
	if len(fixture) != 36 || len(fixture)*8 != Affine4GroupSize*4+32 {
		t.Fatalf("unexpected Affine4_64 layout: %d bytes", len(fixture))
	}
	// The matching encoder fixture independently asserts both FP16 parameter
	// offsets and every packed nibble byte; it does not share packBits/Decode.
	source := make([]float32, Affine4GroupSize)
	for i := range source {
		source[i] = -2 + float32(i%16)*0.5
	}
	encoded, err := EncodeAffine4_64(source)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(encoded, fixture[:]) {
		t.Fatalf("encoded Affine4_64 bytes=% x, want fixture % x", encoded, fixture)
	}
	for _, value := range []float32{0, -2.5, 1.25} {
		src := make([]float32, Affine4GroupSize*3)
		for i := range src {
			src[i] = value
		}
		p, err := EncodeAffine4_64(src)
		if err != nil {
			t.Fatalf("constant %g: %v", value, err)
		}
		got, err := DecodeAffine4_64(p)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range got {
			if math.Abs(float64(v-value)) > 1e-3 {
				t.Fatalf("constant=%g index=%d decoded=%g", value, i, v)
			}
		}
	}
}

func TestAffine4_64DeterminismAndInvalidInputs(t *testing.T) {
	rng := rand.New(rand.NewSource(0xA464))
	src := make([]float32, Affine4GroupSize*19)
	for i := range src {
		src[i] = float32(rng.NormFloat64()*0.9 + 0.15*math.Sin(float64(i)*0.037))
	}
	a, err := EncodeAffine4_64(src)
	if err != nil {
		t.Fatal(err)
	}
	b, err := EncodeAffine4_64(src)
	if err != nil {
		t.Fatal(err)
	}
	if string(a) != string(b) {
		t.Fatal("Affine4_64 encoding is not deterministic")
	}
	if len(a) != len(src)/Affine4GroupSize*Affine4GroupBytes {
		t.Fatalf("packed=%d want=%d", len(a), len(src)/64*36)
	}
	decoded, err := DecodeAffine4_64(a)
	if err != nil {
		t.Fatal(err)
	}
	if len(decoded) != len(src) {
		t.Fatalf("decoded=%d source=%d", len(decoded), len(src))
	}
	for i, value := range decoded {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			t.Fatalf("non-finite decoded value at %d", i)
		}
	}
	if _, err := EncodeAffine4_64(make([]float32, 63)); err == nil {
		t.Fatal("accepted unaligned weights")
	}
	bad := make([]float32, 64)
	bad[11] = float32(math.NaN())
	if _, err := EncodeAffine4_64(bad); err == nil {
		t.Fatal("accepted NaN")
	}
	for _, value := range []float32{1e10, 1e-12} {
		v := make([]float32, 64)
		for i := range v {
			v[i] = value
		}
		if _, err := EncodeAffine4_64(v); err == nil {
			t.Fatalf("accepted unrepresentable constant %g", value)
		}
	}
	if _, err := DecodeAffine4_64(make([]byte, 35)); err == nil {
		t.Fatal("accepted malformed packed length")
	}
	for _, h := range []uint16{0, 0x7c00, 0xfc00, 0x7e00} {
		p := make([]byte, 36)
		binary.LittleEndian.PutUint16(p, h)
		binary.LittleEndian.PutUint16(p[2:], 0x3c00)
		if _, err := DecodeAffine4_64(p); err == nil {
			t.Fatalf("accepted invalid scale %04x", h)
		}
	}
	for _, h := range []uint16{0x7c00, 0xfc00, 0x7e00} {
		p := make([]byte, 36)
		binary.LittleEndian.PutUint16(p, 0x3c00)
		binary.LittleEndian.PutUint16(p[2:], h)
		if _, err := DecodeAffine4_64(p); err == nil {
			t.Fatalf("accepted invalid minimum %04x", h)
		}
	}
}

func TestAffine4_64MatVecMatchesActivationGroups(t *testing.T) {
	const rows, cols = 3, 128
	weights, x := make([]float32, rows*cols), make([]float32, cols)
	for i := range weights {
		weights[i] = float32(0.45 + 0.8*math.Sin(float64(i)*0.071) - 0.25*math.Cos(float64(i)*0.019))
	}
	for i := range x {
		x[i] = float32(1.1*math.Sin(float64(i)*0.13) + 0.35*math.Cos(float64(i)*0.027))
	}
	packed, err := EncodeAffine4_64(weights)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := DecodeAffine4_64(packed)
	if err != nil {
		t.Fatal(err)
	}
	for _, mode := range []ActivationMode{ActivationQ8Group32, ActivationQ15Group16} {
		got, err := MatVecAffine4_64(packed, rows, cols, x, mode)
		if err != nil {
			t.Fatal(err)
		}
		qx, scales, group, err := quantizeActivationForTest(x, mode)
		if err != nil {
			t.Fatal(err)
		}
		for row := 0; row < rows; row++ {
			var want float64
			for start, g := 0, 0; start < cols; start, g = start+group, g+1 {
				var dot float64
				for i := 0; i < group; i++ {
					dot += float64(decoded[row*cols+start+i]) * float64(qx[start+i])
				}
				want += dot * float64(scales[g])
			}
			if math.Abs(float64(got[row])-want) > 2e-4*math.Max(1, math.Abs(want)) {
				t.Fatalf("mode=%d row=%d got=%.9g want=%.9g", mode, row, got[row], want)
			}
		}
	}
	if _, err := MatVecAffine4_64(packed, rows, cols, x, ActivationMode(99)); err == nil {
		t.Fatal("accepted invalid activation mode")
	}
	if _, err := MatVecAffine4_64(packed[:len(packed)-1], rows, cols, x, ActivationQ8Group32); err == nil {
		t.Fatal("accepted malformed packed matrix")
	}
	badParams := append([]byte(nil), packed...)
	binary.LittleEndian.PutUint16(badParams, 0x7c00)
	if _, err := MatVecAffine4_64(badParams, rows, cols, x, ActivationQ8Group32); err == nil {
		t.Fatal("accepted non-finite packed scale")
	}
	badParams = append([]byte(nil), packed...)
	binary.LittleEndian.PutUint16(badParams[2:], 0x7e00)
	if _, err := MatVecAffine4_64(badParams, rows, cols, x, ActivationQ8Group32); err == nil {
		t.Fatal("accepted non-finite packed minimum")
	}
	x[0] = float32(math.Inf(1))
	if _, err := MatVecAffine4_64(packed, rows, cols, x, ActivationQ8Group32); err == nil {
		t.Fatal("accepted non-finite activation")
	}
}

func TestFP16ScaleRangeGuards(t *testing.T) {
	tooLarge, tooSmall := make([]float32, 32), make([]float32, 32)
	for i := range tooLarge {
		tooLarge[i] = 1e10
		tooSmall[i] = 1e-12
	}
	if _, err := Encode(tooLarge); err == nil {
		t.Fatal("symmetric encoder accepted FP16 scale overflow")
	}
	if _, err := Encode(tooSmall); err == nil {
		t.Fatal("symmetric encoder accepted FP16 scale underflow")
	}
	constant := make([]float32, 64)
	for i := range constant {
		constant[i] = -2.5
	}
	p, err := EncodeAffine(constant)
	if err != nil {
		t.Fatal(err)
	}
	got, err := DecodeAffine(p)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		if math.Abs(float64(v+2.5)) > 1e-3 {
			t.Fatalf("negative constant group index %d got %g", i, v)
		}
	}
	zero := make([]float32, 64)
	p, err = EncodeAffine(zero)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = DecodeAffine(p); err != nil {
		t.Fatal(err)
	}
	large := make([]float32, 64)
	for i := range large {
		large[i] = 1e10
	}
	if _, err := EncodeAffine(large); err == nil {
		t.Fatal("affine encoder accepted FP16 minimum overflow")
	}
}

func TestDecodeAffineRejectsNonFiniteParameters(t *testing.T) {
	for _, h := range []uint16{0x7c00, 0xfc00, 0x7e00} {
		p := make([]byte, AffineGroupBytes)
		binary.LittleEndian.PutUint16(p, h)
		if _, err := DecodeAffine(p); err == nil {
			t.Fatalf("accepted invalid scale %04x", h)
		}
		binary.LittleEndian.PutUint16(p, 0x3c00)
		binary.LittleEndian.PutUint16(p[2:], h)
		if _, err := DecodeAffine(p); err == nil {
			t.Fatalf("accepted invalid minimum %04x", h)
		}
	}
}

func TestDeterministicRandomPackUnpack(t *testing.T) {
	rng := rand.New(rand.NewSource(20261122))
	src := make([]float32, 32*257)
	for i := range src {
		src[i] = float32(rng.NormFloat64() * 0.8)
	}
	a, err := Encode(src)
	if err != nil {
		t.Fatal(err)
	}
	b, err := Encode(src)
	if err != nil {
		t.Fatal(err)
	}
	if string(a) != string(b) {
		t.Fatal("encoding is not deterministic")
	}
	decoded, err := Decode(a)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range decoded {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite decoded value %d", i)
		}
	}
}

func TestRejectInvalidInputs(t *testing.T) {
	if _, err := Encode(make([]float32, 31)); err == nil {
		t.Fatal("accepted unaligned weights")
	}
	if _, err := Encode([]float32{float32(math.NaN())}); err == nil {
		t.Fatal("accepted NaN")
	}
	if _, err := Decode(make([]byte, 13)); err == nil {
		t.Fatal("accepted malformed packed data")
	}
	p := make([]byte, 14)
	p[2] = 0x55
	p[6] = 0x55
	p[10] = 0x55 // code 7 in index zero
	if _, err := Decode(p); err == nil {
		t.Fatal("accepted reserved code")
	}
}

func TestReferenceMatVecMatchesExplicitQuantizedDot(t *testing.T) {
	weights := make([]float32, 64)
	for i := range weights {
		weights[i] = float32((i%7)-3) * 0.25
	}
	x := make([]float32, 64)
	for i := range x {
		x[i] = float32(math.Cos(float64(i)) * 1.7)
	}
	p, err := Encode(weights)
	if err != nil {
		t.Fatal(err)
	}
	for _, mode := range []ActivationMode{ActivationQ8Group32, ActivationQ15Group16} {
		got, err := MatVec(p, 1, 64, x, mode)
		if err != nil {
			t.Fatal(err)
		}
		// Decode the exact integer codes and independently reproduce v7 scales.
		var want float32
		for g := 0; g < 2; g++ {
			ws := groupScale(p, g)
			if mode == ActivationQ8Group32 {
				max := float32(0)
				for _, v := range x[g*32 : (g+1)*32] {
					if a := float32(math.Abs(float64(v))); a > max {
						max = a
					}
				}
				xs := float32(1)
				if max > 1e-20 {
					xs = max / 127
				}
				var dot int64
				for i := 0; i < 32; i++ {
					q := int(math.RoundToEven(float64(x[g*32+i] / xs)))
					if q < -127 {
						q = -127
					}
					if q > 127 {
						q = 127
					}
					dot += int64(weightCode(p, g, i)) * int64(q)
				}
				want += float32(dot) * ws * xs
			} else {
				for h := 0; h < 2; h++ {
					max := float32(0)
					for _, v := range x[g*32+h*16 : g*32+(h+1)*16] {
						if a := float32(math.Abs(float64(v))); a > max {
							max = a
						}
					}
					xs := float32(1)
					if max > 1e-20 {
						xs = max / 32767
					}
					var dot int64
					for i := 0; i < 16; i++ {
						q := int(math.RoundToEven(float64(x[g*32+h*16+i] / xs)))
						if q < -32767 {
							q = -32767
						}
						if q > 32767 {
							q = 32767
						}
						dot += int64(weightCode(p, g, h*16+i)) * int64(q)
					}
					want += float32(dot) * ws * xs
				}
			}
		}
		if math.Abs(float64(got[0]-want)) > 1e-5 {
			t.Fatalf("mode %d got %.8f want %.8f", mode, got[0], want)
		}
	}
}

func TestBlock16AffineBitPackingAndExactSize(t *testing.T) {
	packed := make([]byte, Block16AffineBytes)
	binary.LittleEndian.PutUint16(packed, 0x3c00)     // global scale = 1
	binary.LittleEndian.PutUint16(packed[2:], 0x0000) // bias = 0
	for i := 0; i < Block16AffineSize; i++ {
		packBits(packed[16:112], i*3, 3, uint32(i%8))
	}
	for i := 0; i < 16; i++ {
		packBits(packed[4:16], i*6, 6, uint32(1+(i*7)%63))
	}
	for i := 0; i < Block16AffineSize; i++ {
		if got := unpackBits(packed[16:112], i*3, 3); got != uint32(i%8) {
			t.Fatalf("3-bit plane index=%d got=%d want=%d", i, got, i%8)
		}
	}
	for i := 0; i < 16; i++ {
		if got := unpackBits(packed[4:16], i*6, 6); got != uint32(1+(i*7)%63) {
			t.Fatalf("6-bit local scale index=%d got=%d", i, got)
		}
	}
	decoded, err := DecodeBlock16Affine(packed)
	if err != nil {
		t.Fatal(err)
	}
	for i, got := range decoded {
		want := float32(i%8-4) * float32(1+((i/16)*7)%63)
		if got != want {
			t.Fatalf("decoded 3-bit code index=%d got=%g want=%g", i, got, want)
		}
	}
	if len(packed)*8 != Block16AffineSize*3+16*6+32 {
		t.Fatalf("layout is not exactly 3.5bpw: %d bytes", len(packed))
	}
}

func TestBlock16AffineRoundTripAndDeterminism(t *testing.T) {
	rng := rand.New(rand.NewSource(0xB16A))
	src := make([]float32, Block16AffineSize*3)
	for i := range src {
		src[i] = float32(rng.NormFloat64()*0.55 + 0.35*math.Sin(float64(i)*0.031))
	}
	a, err := EncodeBlock16Affine(src)
	if err != nil {
		t.Fatal(err)
	}
	b, err := EncodeBlock16Affine(src)
	if err != nil {
		t.Fatal(err)
	}
	if len(a) != 3*Block16AffineBytes {
		t.Fatalf("packed=%d want=%d", len(a), 3*Block16AffineBytes)
	}
	if string(a) != string(b) {
		t.Fatal("Block16Affine encoding is not deterministic")
	}
	got, err := DecodeBlock16Affine(a)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(src) {
		t.Fatalf("decoded=%d source=%d", len(got), len(src))
	}
	for i, v := range got {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite decode at %d", i)
		}
	}
}

func TestBlock16AffineConstantAndZeroBlocks(t *testing.T) {
	for _, value := range []float32{0, -2.5, 1.25} {
		src := make([]float32, Block16AffineSize)
		for i := range src {
			src[i] = value
		}
		packed, err := EncodeBlock16Affine(src)
		if err != nil {
			t.Fatalf("value=%g: %v", value, err)
		}
		got, err := DecodeBlock16Affine(packed)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range got {
			if math.Abs(float64(v-value)) > 1e-3 {
				t.Fatalf("value=%g index=%d decoded=%g", value, i, v)
			}
		}
	}
}

func TestBlock16AffineRejectsInvalidInputsAndParameters(t *testing.T) {
	if _, err := EncodeBlock16Affine(make([]float32, 255)); err == nil {
		t.Fatal("accepted unaligned source")
	}
	bad := make([]float32, Block16AffineSize)
	bad[7] = float32(math.NaN())
	if _, err := EncodeBlock16Affine(bad); err == nil {
		t.Fatal("accepted NaN")
	}
	for _, value := range []float32{1e10, 1e-12} {
		v := make([]float32, Block16AffineSize)
		for i := range v {
			v[i] = value
		}
		if _, err := EncodeBlock16Affine(v); err == nil {
			t.Fatalf("accepted unrepresentable constant %g", value)
		}
	}
	if _, err := DecodeBlock16Affine(make([]byte, Block16AffineBytes-1)); err == nil {
		t.Fatal("accepted malformed packed size")
	}
	for _, h := range []uint16{0x0000, 0x7c00, 0xfc00, 0x7e00} {
		p := make([]byte, Block16AffineBytes)
		binary.LittleEndian.PutUint16(p, h)
		binary.LittleEndian.PutUint16(p[2:], 0x3c00)
		if _, err := DecodeBlock16Affine(p); err == nil {
			t.Fatalf("accepted invalid global scale %04x", h)
		}
	}
	for _, h := range []uint16{0x7c00, 0xfc00, 0x7e00} {
		p := make([]byte, Block16AffineBytes)
		binary.LittleEndian.PutUint16(p, 0x3c00)
		binary.LittleEndian.PutUint16(p[2:], h)
		if _, err := DecodeBlock16Affine(p); err == nil {
			t.Fatalf("accepted invalid bias %04x", h)
		}
	}
}

func TestBlock16AffineReferenceMatVecActivationModes(t *testing.T) {
	const rows, cols = 2, Block16AffineSize
	weights := make([]float32, rows*cols)
	for i := range weights {
		weights[i] = float32(0.3 + 0.8*math.Sin(float64(i)*0.071) + 0.2*math.Cos(float64(i)*0.013))
	}
	packed, err := EncodeBlock16Affine(weights)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := DecodeBlock16Affine(packed)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(1.1*math.Sin(float64(i)*0.17) - 0.4*math.Cos(float64(i)*0.037))
	}
	for _, mode := range []ActivationMode{ActivationQ8Group32, ActivationQ15Group16} {
		got, err := MatVecBlock16Affine(packed, rows, cols, x, mode)
		if err != nil {
			t.Fatal(err)
		}
		qx, scales, group, err := quantizeActivationForTest(x, mode)
		if err != nil {
			t.Fatal(err)
		}
		for row := 0; row < rows; row++ {
			var want float64
			for start, g := 0, 0; start < cols; start, g = start+group, g+1 {
				var dot float64
				for i := 0; i < group; i++ {
					dot += float64(decoded[row*cols+start+i]) * float64(qx[start+i])
				}
				want += dot * float64(scales[g])
			}
			if math.Abs(float64(got[row])-want) > 2e-4*math.Max(1, math.Abs(want)) {
				t.Fatalf("mode=%d row=%d got=%.9g want=%.9g", mode, row, got[row], want)
			}
		}
	}
}

func TestBlock16AffineWeightedUniformParity(t *testing.T) {
	rng := rand.New(rand.NewSource(0xB16A77))
	src := make([]float32, 2*Block16AffineSize)
	for i := range src {
		src[i] = float32(rng.NormFloat64()*0.7 + math.Sin(float64(i)*0.03))
	}
	uniform := make([]float32, Block16AffineSize)
	for i := range uniform {
		uniform[i] = 1
	}
	a, err := EncodeBlock16Affine(src)
	if err != nil {
		t.Fatal(err)
	}
	b, err := EncodeBlock16AffineWeighted(src, uniform)
	if err != nil {
		t.Fatal(err)
	}
	if string(a) != string(b) {
		t.Fatal("uniform weighted encoding differs from EncodeBlock16Affine wrapper")
	}
}

func TestBlock16AffineWeightedImportanceValidationAndZeroGroups(t *testing.T) {
	src := make([]float32, Block16AffineSize)
	for i := range src {
		src[i] = float32(0.4 + math.Sin(float64(i)*0.09))
	}
	importance := make([]float32, Block16AffineSize)
	for i := 16; i < len(importance); i++ {
		importance[i] = 1
	}
	packed, err := EncodeBlock16AffineWeighted(src, importance)
	if err != nil {
		t.Fatalf("zero-importance local group should be supported: %v", err)
	}
	decoded, err := DecodeBlock16Affine(packed)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 16; i++ {
		if decoded[i] != decoded[0] {
			t.Fatalf("zero-importance group should decode to shared bias: index=%d value=%g bias=%g", i, decoded[i], decoded[0])
		}
	}
	if _, err := EncodeBlock16AffineWeighted(src, make([]float32, Block16AffineSize)); err == nil {
		t.Fatal("accepted all-zero importance")
	}
	if _, err := EncodeBlock16AffineWeighted(src, make([]float32, Block16AffineSize-1)); err == nil {
		t.Fatal("accepted importance width not divisible by 256")
	}
	for _, bad := range []float32{-1, float32(math.NaN()), float32(math.Inf(1))} {
		weights := make([]float32, Block16AffineSize)
		for i := range weights {
			weights[i] = 1
		}
		weights[7] = bad
		if _, err := EncodeBlock16AffineWeighted(src, weights); err == nil {
			t.Fatalf("accepted invalid importance value %g", bad)
		}
	}
}

func TestBlock16AffineWeightedDeterminismAndEdgeValues(t *testing.T) {
	importance := make([]float32, Block16AffineSize)
	for i := range importance {
		importance[i] = float32(0.1 + float64((i*13)%17))
	}
	for _, value := range []float32{0, -2.5, 1.25} {
		src := make([]float32, Block16AffineSize)
		for i := range src {
			src[i] = value
		}
		a, err := EncodeBlock16AffineWeighted(src, importance)
		if err != nil {
			t.Fatalf("constant=%g: %v", value, err)
		}
		b, err := EncodeBlock16AffineWeighted(src, importance)
		if err != nil {
			t.Fatal(err)
		}
		if string(a) != string(b) {
			t.Fatalf("constant=%g weighted encoding is not deterministic", value)
		}
		decoded, err := DecodeBlock16Affine(a)
		if err != nil {
			t.Fatal(err)
		}
		for i, got := range decoded {
			if math.Abs(float64(got-value)) > 1e-3 {
				t.Fatalf("constant=%g index=%d decoded=%g", value, i, got)
			}
		}
	}
}

func quantizeActivationForTest(x []float32, mode ActivationMode) ([]int32, []float32, int, error) {
	group, limit := 32, 127
	if mode == ActivationQ15Group16 {
		group, limit = 16, 32767
	}
	if len(x) == 0 || len(x)%group != 0 {
		return nil, nil, 0, ErrInvalidInput
	}
	q, scales := make([]int32, len(x)), make([]float32, len(x)/group)
	for g := range scales {
		start, maxAbs := g*group, float32(0)
		for _, v := range x[start : start+group] {
			if a := float32(math.Abs(float64(v))); a > maxAbs {
				maxAbs = a
			}
		}
		s := float32(1)
		if maxAbs > 1e-20 {
			s = maxAbs / float32(limit)
		}
		scales[g] = s
		for i, v := range x[start : start+group] {
			z := int(math.RoundToEven(float64(v / s)))
			if z < -limit {
				z = -limit
			}
			if z > limit {
				z = limit
			}
			q[start+i] = int32(z)
		}
	}
	return q, scales, group, nil
}
