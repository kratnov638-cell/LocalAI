package gguf

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

func TestDequantizeIntoMatchesAllocatingReference(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for _, typ := range []uint32{0, 1, 2, 3, 6, 7, 8, 12, 13, 14} {
		block, bpb, err := blockLayout(typ)
		if err != nil {
			t.Fatalf("type %d block layout: %v", typ, err)
		}
		elements := int(block) * 5
		raw := make([]byte, int(bpb)*5)
		if _, err := rng.Read(raw); err != nil {
			t.Fatal(err)
		}
		want, err := Dequantize(raw, typ, elements)
		if err != nil {
			t.Fatalf("type %d reference: %v", typ, err)
		}
		got := make([]float32, elements)
		if err := DequantizeInto(raw, typ, got); err != nil {
			t.Fatalf("type %d into: %v", typ, err)
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("type %d element %d: into=%g reference=%g", typ, i, got[i], want[i])
			}
		}
	}
}

func TestDequantizeIntoRejectsInvalidBuffers(t *testing.T) {
	if err := DequantizeInto(nil, 99, nil); err == nil {
		t.Fatal("unsupported type was accepted")
	}
	if err := DequantizeInto(nil, 2, make([]float32, 31)); err == nil {
		t.Fatal("misaligned destination was accepted")
	}
	if err := DequantizeInto(nil, 2, make([]float32, 32)); err == nil {
		t.Fatal("short packed source was accepted")
	}
}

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
