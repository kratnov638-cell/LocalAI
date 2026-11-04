package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func putString(b *bytes.Buffer, s string) {
	_ = binary.Write(b, binary.LittleEndian, uint64(len(s)))
	b.WriteString(s)
}
func TestOpenReadsGGUFv3AndTensor(t *testing.T) {
	var b bytes.Buffer
	b.WriteString("GGUF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(3))
	_ = binary.Write(&b, binary.LittleEndian, uint64(1))
	_ = binary.Write(&b, binary.LittleEndian, uint64(2))
	putString(&b, "general.architecture")
	_ = binary.Write(&b, binary.LittleEndian, uint32(stringType))
	putString(&b, "llama")
	putString(&b, "general.alignment")
	_ = binary.Write(&b, binary.LittleEndian, uint32(uint32Type))
	_ = binary.Write(&b, binary.LittleEndian, uint32(32))
	putString(&b, "test.weight")
	_ = binary.Write(&b, binary.LittleEndian, uint32(2))
	_ = binary.Write(&b, binary.LittleEndian, uint64(2))
	_ = binary.Write(&b, binary.LittleEndian, uint64(2))
	_ = binary.Write(&b, binary.LittleEndian, uint32(0))
	_ = binary.Write(&b, binary.LittleEndian, uint64(0))
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	dataStart := b.Len()
	for _, v := range []float32{1, 2, 3, 4} {
		_ = binary.Write(&b, binary.LittleEndian, v)
	}
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if g.Version != 3 || g.Metadata["general.architecture"] != "llama" {
		t.Fatalf("bad header/metadata: %#v", g.Metadata)
	}
	if g.Tensors["test.weight"].Offset != uint64(dataStart) {
		t.Fatalf("wrong tensor offset: %+v", g.Tensors["test.weight"])
	}
	packedA, err := g.TensorData("test.weight")
	if err != nil {
		t.Fatal(err)
	}
	packedB, err := g.TensorData("test.weight")
	if err != nil {
		t.Fatal(err)
	}
	if len(packedA) == 0 || &packedA[0] != &packedB[0] {
		t.Fatal("TensorData did not reuse its cached packed buffer")
	}
	got, err := g.MatVec("test.weight", []float32{2, 3}, 2)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{8, 18}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-6 {
			t.Fatalf("got %v want %v", got, want)
		}
	}
	batched, err := g.MatMul("test.weight", [][]float32{{2, 3}, {-1, 4}}, 2)
	if err != nil {
		t.Fatal(err)
	}
	batchedWant := [][]float32{{8, 18}, {7, 13}}
	for token := range batchedWant {
		for row := range batchedWant[token] {
			if math.Abs(float64(batched[token][row]-batchedWant[token][row])) > 1e-6 {
				t.Fatalf("MatMul[%d][%d]=%v want %v", token, row, batched[token][row], batchedWant[token][row])
			}
		}
	}
}
