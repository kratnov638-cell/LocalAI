//go:build windows && amd64

package nativequant_test

import (
	"encoding/binary"
	"math"
	"testing"

	"localai/internal/gguf"
	"localai/internal/nativequant"
)

func TestExistingDLLQ8MatVec(t *testing.T) {
	raw := make([]byte, 34)
	binary.LittleEndian.PutUint16(raw, 0x3800) // d = 0.5
	for i := 0; i < 32; i++ {
		raw[2+i] = 1
	}
	x := make([]float32, 32)
	for i := range x {
		x[i] = 1
	}
	got, ok, err := nativequant.MatVec(raw, x, 1, 32, 8, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !ok {
		t.Skipf("existing native_quant_v5.dll is unavailable: %v", nativequant.Status())
	}
	w, err := gguf.Dequantize(raw, 8, 32)
	if err != nil {
		t.Fatal(err)
	}
	var want float32
	for i := range w {
		want += w[i] * x[i]
	}
	if math.Abs(float64(got[0]-want)) > 1e-4 {
		t.Fatalf("native Q8_0 matvec mismatch: got %.8f want %.8f", got[0], want)
	}
}

func TestExistingDLLQ8MatMul(t *testing.T) {
	raw := make([]byte, 2*34)
	for row := 0; row < 2; row++ {
		binary.LittleEndian.PutUint16(raw[row*34:], 0x3800) // d = 0.5
		for i := 0; i < 32; i++ {
			raw[row*34+2+i] = byte(row + 1)
		}
	}
	x := make([]float32, 2*32)
	for i := 0; i < 32; i++ {
		x[i] = 1
		x[32+i] = 2
	}
	got, ok, err := nativequant.MatMul(raw, x, 2, 32, 2, 8, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !ok {
		t.Skipf("existing native_quant_v5.dll is unavailable: %v", nativequant.Status())
	}
	// Input vectors are [tokens, cols], output is [tokens, rows].
	want := [][]float32{{16, 32}, {32, 64}}
	for token := range want {
		for row := range want[token] {
			if math.Abs(float64(got[token*2+row]-want[token][row])) > 1e-4 {
				t.Fatalf("native Q8_0 matmul[%d][%d]=%.8f want %.8f", token, row, got[token*2+row], want[token][row])
			}
		}
	}
}

func TestExistingDLLQuantizedMatVecs(t *testing.T) {
	tests := []struct {
		name string
		typ  uint32
		cols int
		size int
	}{
		{"Q4_0", 2, 32, 18},
		{"Q8_0", 8, 32, 34},
		{"Q4_K", 12, 256, 144},
		{"Q5_K", 13, 256, 176},
		{"Q6_K", 14, 256, 210},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := make([]byte, tt.size)
			binary.LittleEndian.PutUint16(raw, 0x3c00) // d = 1
			if tt.typ == 12 || tt.typ == 13 {
				// Eight group scales set to one; all group minima remain zero.
				for i := 0; i < 4; i++ {
					raw[4+i] = 1
					raw[8+i] = 1
				}
			}
			if tt.typ == 14 {
				for i := 0; i < 16; i++ {
					raw[192+i] = 1
				}
			}
			for i := 2; i < len(raw); i++ {
				if tt.typ == 12 || tt.typ == 13 {
					if i < 16 {
						continue
					}
				}
				if tt.typ == 14 && i >= 192 {
					continue
				}
				raw[i] = byte(i*37 + 11)
			}
			// Restore the scales after filling packed quantized fields.
			if tt.typ == 12 || tt.typ == 13 {
				for i := 0; i < 4; i++ {
					raw[4+i] = 1
					raw[8+i] = 1
				}
			}
			if tt.typ == 14 {
				for i := 0; i < 16; i++ {
					raw[192+i] = 1
				}
			}
			if tt.typ == 14 {
				binary.LittleEndian.PutUint16(raw[208:], 0x3c00)
			}
			x := make([]float32, tt.cols)
			for i := range x {
				x[i] = 1
			}
			got, ok, err := nativequant.MatVec(raw, x, 1, tt.cols, tt.typ, 1)
			if err != nil {
				t.Fatal(err)
			}
			if !ok {
				t.Skipf("native DLL unavailable: %v", nativequant.Status())
			}
			weights, err := gguf.Dequantize(raw, tt.typ, tt.cols)
			if err != nil {
				t.Fatal(err)
			}
			var want float32
			for _, v := range weights {
				want += v
			}
			if math.Abs(float64(got[0]-want)) > 2e-2 {
				t.Fatalf("native %s matvec mismatch: got %.6f want %.6f", tt.name, got[0], want)
			}
			vectors := make([]float32, tt.cols*2)
			for i := 0; i < tt.cols; i++ {
				vectors[i] = 1
				vectors[tt.cols+i] = 0.5
			}
			batched, used, err := nativequant.MatMul(raw, vectors, 1, tt.cols, 2, tt.typ, 1)
			if err != nil {
				t.Fatal(err)
			}
			if !used {
				t.Fatalf("native %s matmul unexpectedly unavailable", tt.name)
			}
			if math.Abs(float64(batched[0]-want)) > 2e-2 || math.Abs(float64(batched[1]-want*0.5)) > 2e-2 {
				t.Fatalf("native %s matmul mismatch: got %v want [%v %v]", tt.name, batched, want, want*0.5)
			}
		})
	}
}
