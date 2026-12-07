package q3kref

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestBlockLayoutAndOffsets(t *testing.T) {
	if BlockValues != 256 || BlockBytes != 110 {
		t.Fatalf("unexpected Q3_K dimensions: %d values / %d bytes", BlockValues, BlockBytes)
	}
	block := make([]byte, BlockBytes)
	// A hand-authored block with d=1 and all local scales=1. A zeroed
	// hmask means the low two-bit code is interpreted in [-4,-1].
	binary.LittleEndian.PutUint16(block[dOffset:], float32ToHalf(1))
	var scaleCodes [16]int
	for i := range scaleCodes {
		scaleCodes[i] = 1
	}
	packScales(block[scalesOffset:scalesOffset+12], scaleCodes[:])
	got, err := Decode(block)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		if v != -4 {
			t.Fatalf("decoded[%d]=%g, want -4", i, v)
		}
	}
	if block[dOffset] != 0x00 || block[dOffset+1] != 0x3c {
		t.Fatalf("FP16 d bytes = %02x %02x, want 00 3c", block[dOffset], block[dOffset+1])
	}
}

func TestQ3CodePackingAcrossPlanesAndHMask(t *testing.T) {
	block := make([]byte, BlockBytes)
	for i := 0; i < BlockValues; i++ {
		q := i/32 - 4 // each 32-value quarter exercises one signed level
		setQ3Code(block, i, q)
	}
	for i := 0; i < BlockValues; i++ {
		want := i/32 - 4
		if got := getQ3Code(block, i); got != want {
			t.Fatalf("code[%d]=%d, want %d", i, got, want)
		}
	}
	// At lane 0, each hmask bit represents the matching 32-value quarter.
	if got, want := block[hmaskOffset], byte(0xf0); got != want {
		t.Fatalf("hmask[0]=%08b, want %08b", got, want)
	}
	// qs[0] stores indices 0,32,64,96 in successive 2-bit lanes.
	if got, want := block[qsOffset], byte(0xe4); got != want {
		t.Fatalf("qs[0]=%08b, want %08b", got, want)
	}
	var scaleCodes [16]int
	for i := range scaleCodes {
		scaleCodes[i] = 1
	}
	packScales(block[scalesOffset:scalesOffset+12], scaleCodes[:])
	binary.LittleEndian.PutUint16(block[dOffset:], float32ToHalf(1))
	decoded, err := Decode(block)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range decoded {
		want := float32(i/32 - 4)
		if value != want {
			t.Fatalf("Decode[%d]=%g, want %g", i, value, want)
		}
	}
}

func TestScalePackingAllSignedSixBitValues(t *testing.T) {
	var src [16]int
	for i := range src {
		src[i] = i*4 - 32
	}
	packed := make([]byte, 12)
	packScales(packed, src[:])
	wantBytes := []byte{0x00, 0x44, 0x88, 0xcc, 0x00, 0x44, 0x88, 0xcc, 0xe4, 0xe4, 0xe4, 0xe4}
	for i := range wantBytes {
		if packed[i] != wantBytes[i] {
			t.Fatalf("packed scale byte[%d]=%02x, want %02x", i, packed[i], wantBytes[i])
		}
	}
	var got [16]int
	unpackScales(packed, got[:])
	for i := range src {
		if got[i] != src[i] {
			t.Fatalf("scale[%d]=%d, want %d (packed=% x)", i, got[i], src[i], packed)
		}
	}
	// Explicit boundary values exercise signed -32 and +31 payloads.
	for i := range src {
		src[i] = -32
	}
	src[15] = 31
	clear(packed)
	packScales(packed, src[:])
	unpackScales(packed, got[:])
	for i := range src {
		if got[i] != src[i] {
			t.Fatalf("boundary scale[%d]=%d, want %d", i, got[i], src[i])
		}
	}
}

func TestEncodeDecodeDeterministicAndRoundTrip(t *testing.T) {
	src := make([]float32, 2*BlockValues)
	for i := range src {
		x := float64(i%37-18) / 11
		src[i] = float32(math.Sin(x)*0.8 + math.Cos(x*0.37)*0.2)
	}
	a, err := Encode(src)
	if err != nil {
		t.Fatal(err)
	}
	b, err := Encode(src)
	if err != nil {
		t.Fatal(err)
	}
	if len(a) != 2*BlockBytes {
		t.Fatalf("encoded length=%d, want %d", len(a), 2*BlockBytes)
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("encoding is not deterministic at byte %d", i)
		}
	}
	decoded, err := Decode(a)
	if err != nil {
		t.Fatal(err)
	}
	if len(decoded) != len(src) {
		t.Fatalf("decoded length=%d, want %d", len(decoded), len(src))
	}
	var mse, energy float64
	for i := range src {
		d := float64(src[i] - decoded[i])
		mse += d * d
		energy += float64(src[i]) * float64(src[i])
		if math.IsNaN(float64(decoded[i])) || math.IsInf(float64(decoded[i]), 0) {
			t.Fatalf("decoded[%d] is not finite", i)
		}
	}
	relativeRMS := math.Sqrt(mse / energy)
	if relativeRMS > 0.20 {
		t.Fatalf("relative RMS error %.4f exceeds broad smoke-test bound 0.20", relativeRMS)
	}
}

func TestEncodeZeroAndSignExtremes(t *testing.T) {
	zero := make([]float32, BlockValues)
	packed, err := Encode(zero)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := Decode(packed)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range decoded {
		if v != 0 {
			t.Fatalf("zero block decoded[%d]=%g", i, v)
		}
	}

	src := make([]float32, BlockValues)
	for i := range src {
		if i%2 == 0 {
			src[i] = -4
		} else {
			src[i] = 3
		}
	}
	packed, err = Encode(src)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err = Decode(packed)
	if err != nil {
		t.Fatal(err)
	}
	for i := range src {
		if math.Abs(float64(decoded[i]-src[i])) > 0.01 {
			t.Fatalf("extreme decoded[%d]=%g, want %g", i, decoded[i], src[i])
		}
	}
}

func TestInvalidLengthsAndNonFiniteValues(t *testing.T) {
	if _, err := Encode(make([]float32, BlockValues-1)); err == nil {
		t.Fatal("Encode accepted a partial block")
	}
	if _, err := Decode(make([]byte, BlockBytes-1)); err == nil {
		t.Fatal("Decode accepted a partial block")
	}
	bad := make([]float32, BlockValues)
	bad[17] = float32(math.Inf(1))
	if _, err := Encode(bad); err == nil {
		t.Fatal("Encode accepted infinity")
	}
	bad[17] = float32(math.NaN())
	if _, err := Encode(bad); err == nil {
		t.Fatal("Encode accepted NaN")
	}
	bad[17] = math.MaxFloat32
	if _, err := Encode(bad); err == nil {
		t.Fatal("Encode accepted a scale outside FP16 range")
	}

	tiny := make([]float32, BlockValues)
	for i := range tiny {
		tiny[i] = 1e-12
	}
	if _, err := Encode(tiny); err == nil {
		t.Fatal("Encode accepted a nonzero scale that underflows to FP16 zero")
	}

	for _, invalidD := range []uint16{0x7c00, 0x7e00} {
		block := make([]byte, BlockBytes)
		binary.LittleEndian.PutUint16(block[dOffset:], invalidD)
		if _, err := Decode(block); err == nil {
			t.Fatalf("Decode accepted non-finite FP16 d=%04x", invalidD)
		}
	}
}
