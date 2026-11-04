package gguf

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestDequantQ40(t *testing.T) {
	raw := make([]byte, 18)
	binary.LittleEndian.PutUint16(raw, 0x3c00)
	for i := 0; i < 16; i++ {
		raw[2+i] = 0x98
	}
	got, err := Dequantize(raw, 2, 32)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 16; i++ {
		if got[i] != 0 || got[i+16] != 1 {
			t.Fatalf("unexpected Q4_0 values: %v", got[:4])
		}
	}
}
func TestDequantQ80(t *testing.T) {
	raw := make([]byte, 34)
	binary.LittleEndian.PutUint16(raw, 0x3800)
	for i := 0; i < 32; i++ {
		raw[2+i] = byte(int8(i - 16))
	}
	got, err := Dequantize(raw, 8, 32)
	if err != nil {
		t.Fatal(err)
	}
	for i := range got {
		want := float32(i-16) * 0.5
		if math.Abs(float64(got[i]-want)) > 1e-6 {
			t.Fatalf("index %d: got %v want %v", i, got[i], want)
		}
	}
}
func TestUnsupportedQuantFailsExplicitly(t *testing.T) {
	if _, err := Dequantize(nil, 99, 32); err == nil {
		t.Fatal("expected unsupported type error")
	}
}
