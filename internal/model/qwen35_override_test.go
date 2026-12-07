package model

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"localai/internal/gguf"
)

func writeQwen35OverrideFixture(t *testing.T) *gguf.File {
	t.Helper()
	const rows, cols = 3, 4
	weights := []float32{1, 2, 3, 4, -1, .5, 2, 1, .25, -.5, .75, 1.25}
	var b bytes.Buffer
	b.WriteString("GGUF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(3))
	_ = binary.Write(&b, binary.LittleEndian, uint64(1))
	_ = binary.Write(&b, binary.LittleEndian, uint64(0))
	_ = binary.Write(&b, binary.LittleEndian, uint64(len("test.weight")))
	b.WriteString("test.weight")
	_ = binary.Write(&b, binary.LittleEndian, uint32(2))
	_ = binary.Write(&b, binary.LittleEndian, uint64(cols))
	_ = binary.Write(&b, binary.LittleEndian, uint64(rows))
	_ = binary.Write(&b, binary.LittleEndian, uint32(0))
	_ = binary.Write(&b, binary.LittleEndian, uint64(0))
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	for _, value := range weights {
		_ = binary.Write(&b, binary.LittleEndian, value)
	}
	path := filepath.Join(t.TempDir(), "qwen35-override.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = g.Close() })
	return g
}

func TestQwen35ProjectionOverrideNilMatchesNativeMatVec(t *testing.T) {
	g := writeQwen35OverrideFixture(t)
	m := &Qwen35{GGUF: g, matScratch: map[string][]float32{}}
	x := []float32{.5, -1, 2, .25}
	want, err := g.MatVec("test.weight", x, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.mat("test.weight", x)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("nil override output length=%d want=%d", len(got), len(want))
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("nil override changed native MatVec row %d: got=%g want=%g", i, got[i], want[i])
		}
	}
}

func TestQwen35ProjectionOverrideShapeFallbackAndError(t *testing.T) {
	g := writeQwen35OverrideFixture(t)
	m := &Qwen35{GGUF: g, matScratch: map[string][]float32{}}
	x := []float32{.5, -1, 2, .25}
	want, err := g.MatVec("test.weight", x, 0)
	if err != nil {
		t.Fatal(err)
	}
	called := 0
	m.projectionOverride = func(name string, input, dst []float32) (bool, error) {
		called++
		if name != "test.weight" || len(input) != 4 || len(dst) != 3 {
			t.Fatalf("override callback shape/name: name=%q input=%d dst=%d", name, len(input), len(dst))
		}
		copy(dst, []float32{7, 8, 9})
		return true, nil
	}
	got, err := m.mat("test.weight", x)
	if err != nil || called != 1 || !equalFloat32s(got, []float32{7, 8, 9}) {
		t.Fatalf("handled override got=%v called=%d err=%v", got, called, err)
	}

	m.projectionOverride = func(string, []float32, []float32) (bool, error) {
		return false, nil // Explicit decline must retain the exact native path.
	}
	got, err = m.mat("test.weight", x)
	if err != nil || !equalFloat32s(got, want) {
		t.Fatalf("declined override did not fall back to native MatVec: got=%v want=%v err=%v", got, want, err)
	}

	wantErr := errors.New("injected override failure")
	m.projectionOverride = func(string, []float32, []float32) (bool, error) {
		return false, wantErr
	}
	if _, err := m.mat("test.weight", x); !errors.Is(err, wantErr) {
		t.Fatalf("override error=%v, want wrapped/original %v", err, wantErr)
	}
}

func TestQwen35MatBatchDoesNotInvokeProjectionOverride(t *testing.T) {
	g := writeQwen35OverrideFixture(t)
	m := &Qwen35{GGUF: g, matScratch: map[string][]float32{}}
	calls := 0
	m.projectionOverride = func(string, []float32, []float32) (bool, error) {
		calls++
		return false, nil
	}
	inputs := [][]float32{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}
	got, err := m.matBatch("test.weight", inputs, &qwen35SequenceScratch{}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if calls != 0 {
		t.Fatalf("prefill matBatch invoked decode-only override %d times", calls)
	}
	for token, input := range inputs {
		want, err := g.MatVec("test.weight", input, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !equalFloat32s(got[token], want) {
			t.Fatalf("matBatch token %d differs from native MatVec: got=%v want=%v", token, got[token], want)
		}
	}
}

func equalFloat32s(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}
