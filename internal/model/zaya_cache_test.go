package model

import (
	"bytes"
	"container/list"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"localai/internal/gguf"
)

func TestZayaCachedFloatMatVecMatchesReference(t *testing.T) {
	g, err := gguf.Open(makeDenseFixture(t))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	z := &Zaya{GGUF: g, weights: make(map[string][]float32)}
	x := []float32{0.25, -2, 1.5, 3}
	for _, name := range []string{"blk.0.attn_q.weight", "output.weight"} {
		want, matErr := g.MatVec(name, x, 1)
		if matErr != nil {
			t.Fatal(matErr)
		}
		biasName := name[:len(name)-len("weight")] + "bias"
		if _, ok := g.Tensors[biasName]; ok {
			values, readErr := z.weight(biasName)
			if readErr != nil {
				t.Fatal(readErr)
			}
			for i := range want {
				want[i] += values[i]
			}
		}
		for call := 0; call < 2; call++ {
			got, callErr := z.mat(name, x)
			if callErr != nil {
				t.Fatal(callErr)
			}
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("%s call %d row %d: got %v want %v", name, call, i, got[i], want[i])
				}
			}
		}
	}
	if _, ok := z.weights["blk.0.attn_q.weight"]; !ok {
		t.Fatal("F32 projection was not retained in the model weight cache")
	}
}

func TestZayaCachedFloat16MatVecMatchesGGUFReference(t *testing.T) {
	var payload bytes.Buffer
	payload.WriteString("GGUF")
	_ = binary.Write(&payload, binary.LittleEndian, uint32(3))
	_ = binary.Write(&payload, binary.LittleEndian, uint64(1))
	_ = binary.Write(&payload, binary.LittleEndian, uint64(0))
	writeString(&payload, "test.weight")
	_ = binary.Write(&payload, binary.LittleEndian, uint32(2))
	_ = binary.Write(&payload, binary.LittleEndian, uint64(4))
	_ = binary.Write(&payload, binary.LittleEndian, uint64(2))
	_ = binary.Write(&payload, binary.LittleEndian, uint32(1)) // F16
	_ = binary.Write(&payload, binary.LittleEndian, uint64(0))
	for payload.Len()%32 != 0 {
		payload.WriteByte(0)
	}
	for _, value := range []uint16{0x3c00, 0x4000, 0x4200, 0x4400, 0xbc00, 0x3800, 0x4000, 0x3c00} {
		_ = binary.Write(&payload, binary.LittleEndian, value)
	}
	path := filepath.Join(t.TempDir(), "zaya-f16.gguf")
	if err := os.WriteFile(path, payload.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	z := &Zaya{GGUF: g, weights: make(map[string][]float32)}
	x := []float32{0.25, -2, 1.5, 3}
	want, err := g.MatVec("test.weight", x, 1)
	if err != nil {
		t.Fatal(err)
	}
	got, err := z.mat("test.weight", x)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("F16 row %d: got %v want %v", i, got[i], want[i])
		}
	}
}

func TestZayaExpertCacheUsesByteBudgetAndLRU(t *testing.T) {
	z := &Zaya{
		expertCache:           map[string]*list.Element{},
		expertLRU:             list.New(),
		expertCacheLimitBytes: 10,
	}
	z.cacheExpert("layer0#0", expertWeights{name: "layer0", id: 0, packed: make([]byte, 6), bytes: 6})
	z.cacheExpert("layer1#1", expertWeights{name: "layer1", id: 1, values: make([]float32, 1), bytes: 4})
	if z.expertCacheBytes != 10 || z.expertLRU.Len() != 2 {
		t.Fatalf("unexpected cache state: bytes=%d entries=%d", z.expertCacheBytes, z.expertLRU.Len())
	}
	z.cacheExpert("layer2#2", expertWeights{name: "layer2", id: 2, packed: make([]byte, 8), bytes: 8})
	if z.expertCacheBytes != 8 || z.expertLRU.Len() != 1 {
		t.Fatalf("LRU did not evict to fit byte budget: bytes=%d entries=%d", z.expertCacheBytes, z.expertLRU.Len())
	}
	if _, ok := z.expertCache["layer2#2"]; !ok {
		t.Fatal("most recently inserted expert was not retained")
	}
	if _, ok := z.expertCache["layer0#0"]; ok {
		t.Fatal("least recently used expert was not evicted")
	}
}
