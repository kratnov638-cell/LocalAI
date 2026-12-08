package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func putString(b *bytes.Buffer, s string) {
	_ = binary.Write(b, binary.LittleEndian, uint64(len(s)))
	b.WriteString(s)
}

func writeFloatGGUF(t *testing.T, shapeRows, shapeCols int, values []float32) string {
	t.Helper()
	var b bytes.Buffer
	b.WriteString("GGUF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(3))
	_ = binary.Write(&b, binary.LittleEndian, uint64(1))
	_ = binary.Write(&b, binary.LittleEndian, uint64(0))
	putString(&b, "test.weight")
	_ = binary.Write(&b, binary.LittleEndian, uint32(2))
	_ = binary.Write(&b, binary.LittleEndian, uint64(shapeCols))
	_ = binary.Write(&b, binary.LittleEndian, uint64(shapeRows))
	_ = binary.Write(&b, binary.LittleEndian, uint32(0))
	_ = binary.Write(&b, binary.LittleEndian, uint64(0))
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	for _, value := range values {
		_ = binary.Write(&b, binary.LittleEndian, value)
	}
	path := filepath.Join(t.TempDir(), "float-matmul.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestMatMulGoFallbackParallelRowsMatchesSerial(t *testing.T) {
	const rows, cols = 7, 4
	weights := []float32{
		0.1, 0.2, 0.3, 0.4,
		1.1, -0.2, 0.7, 0.9,
		-0.5, 0.6, 1.3, -0.8,
		2.0, 1.0, -1.0, 0.5,
		0.25, -0.75, 1.5, 2.25,
		-1.2, 0.4, 0.8, 1.6,
		3.1, -2.2, 0.05, 0.15,
	}
	vectors := [][]float32{
		{0.3, -1.1, 2.0, 0.7},
		{-0.8, 0.2, 1.4, -0.5},
		{1.0, 0.5, -0.25, 2.0},
	}
	path := writeFloatGGUF(t, rows, cols, weights)
	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()

	got, err := g.MatMul("test.weight", vectors, 3)
	if err != nil {
		t.Fatal(err)
	}
	for token, vector := range vectors {
		for row := 0; row < rows; row++ {
			var want float32
			for col, value := range vector {
				want += weights[row*cols+col] * value
			}
			if math.Float32bits(got[token][row]) != math.Float32bits(want) {
				t.Fatalf("MatMul[%d][%d]=%.9g (0x%08x), serial=%.9g (0x%08x)", token, row, got[token][row], math.Float32bits(got[token][row]), want, math.Float32bits(want))
			}
		}
	}
}

func TestPortableMatVecAndMatMulUseMappedTensorChunks(t *testing.T) {
	const rows, cols = 260, 4
	weights := make([]float32, rows*cols)
	for i := range weights {
		weights[i] = float32((i%17)-8) / 10
	}
	vectors := [][]float32{{0.3, -1.1, 2.0, 0.7}, {-0.8, 0.2, 1.4, -0.5}}
	path := writeFloatGGUF(t, rows, cols, weights)
	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if _, err := g.TensorData("test.weight"); err != nil {
		t.Fatal(err)
	}
	if len(g.mapped) == 0 {
		t.Skip("platform/filesystem does not support mmap")
	}
	assertPortableProducts(t, g, weights, vectors)
}

func TestPreloadMappedTouchesWholeFileWithoutCopying(t *testing.T) {
	path := writeFloatGGUF(t, 64, 32, make([]float32, 64*32))
	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()

	stats, err := g.PreloadMapped(nil)
	if err != nil {
		t.Skipf("platform/filesystem does not support mmap preload: %v", err)
	}
	if stats.Bytes != g.Size() || stats.Pages == 0 {
		t.Fatalf("unexpected preload stats: %+v, file size=%d", stats, g.Size())
	}
	if len(g.mapped) == 0 {
		t.Fatal("preload did not retain the mapped backing used by tensor access")
	}
	if _, err := g.TensorData("test.weight"); err != nil {
		t.Fatalf("tensor access after preload failed: %v", err)
	}
}

func TestLoadIntoRAMRetainsCompleteFileAndServesTensorReadsFromResidentBuffer(t *testing.T) {
	const rows, cols = 64, 32
	weights := make([]float32, rows*cols)
	for i := range weights {
		weights[i] = float32(i) / 17
	}
	path := writeFloatGGUF(t, rows, cols, weights)
	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	stats, err := g.LoadIntoRAM(nil)
	if err != nil {
		t.Fatal(err)
	}
	if stats.Bytes != g.Size() || len(g.resident) != int(g.Size()) {
		t.Fatalf("resident buffer size mismatch: stats=%d resident=%d file=%d", stats.Bytes, len(g.resident), g.Size())
	}
	if len(g.mapped) != 0 {
		t.Fatal("full RAM load unexpectedly created a file mapping")
	}
	// Close the backing file while retaining the resident buffer. Tensor reads
	// must continue to work without a file or mmap fallback.
	g.packedMu.Lock()
	if err := g.file.Close(); err != nil {
		g.packedMu.Unlock()
		t.Fatal(err)
	}
	g.file = nil
	g.packedMu.Unlock()
	raw, err := g.TensorData("test.weight")
	if err != nil {
		t.Fatal(err)
	}
	offset := int(g.Tensors["test.weight"].Offset)
	if len(raw) == 0 || &raw[0] != &g.resident[offset] {
		t.Fatal("TensorData did not return a view into the resident GGUF buffer")
	}
	readback := make([]byte, 16)
	if err := g.ReadAt("test.weight", 0, readback); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(readback, raw[:len(readback)]) {
		t.Fatal("ReadAt did not return bytes from the resident GGUF buffer")
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	if g.resident != nil {
		t.Fatal("Close did not release the resident model buffer")
	}
}

func TestPreloadMappedAndCloseSerializeFileMappingLifecycle(t *testing.T) {
	path := writeFloatGGUF(t, 64, 32, make([]float32, 64*32))
	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	start := make(chan struct{})
	preloadDone := make(chan error, 1)
	closeDone := make(chan error, 1)
	go func() {
		<-start
		_, preloadErr := g.PreloadMapped(nil)
		preloadDone <- preloadErr
	}()
	go func() {
		<-start
		closeDone <- g.Close()
	}()
	close(start)
	if err := <-preloadDone; err != nil && err.Error() != "GGUF file is closed" {
		t.Fatalf("PreloadMapped returned unexpected error: %v", err)
	}
	if err := <-closeDone; err != nil {
		t.Fatalf("Close returned error: %v", err)
	}
	if err := g.Close(); err != nil {
		t.Fatalf("second Close should be idempotent: %v", err)
	}
	if g.file != nil || g.mapped != nil || g.unmap != nil {
		t.Fatal("Close left the GGUF file or mapping active")
	}
}

func TestPortableMatVecAndMatMulUseSequentialReadAtWhenUnmapped(t *testing.T) {
	const rows, cols = 260, 4
	weights := make([]float32, rows*cols)
	for i := range weights {
		weights[i] = float32((i%19)-9) / 7
	}
	vectors := [][]float32{{0.3, -1.1, 2.0, 0.7}, {-0.8, 0.2, 1.4, -0.5}}
	path := writeFloatGGUF(t, rows, cols, weights)
	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	// Force the no-mmap/no-packed-cache case without changing the file handle.
	g.mapAttempted = true
	g.mapped = nil
	g.packedLimit = 0
	assertPortableProducts(t, g, weights, vectors)
}

func assertPortableProducts(t *testing.T, g *File, weights []float32, vectors [][]float32) {
	t.Helper()
	const rows, cols = 260, 4
	for token, vector := range vectors {
		dst := make([]float32, rows)
		if err := g.MatVecInto("test.weight", vector, 4, dst); err != nil {
			t.Fatal(err)
		}
		for row := 0; row < rows; row++ {
			var want float32
			for col, value := range vector {
				want += weights[row*cols+col] * value
			}
			if math.Float32bits(dst[row]) != math.Float32bits(want) {
				t.Fatalf("MatVecInto token=%d row=%d got=%g want=%g", token, row, dst[row], want)
			}
		}
	}
	got, err := g.MatMul("test.weight", vectors, 4)
	if err != nil {
		t.Fatal(err)
	}
	for token, vector := range vectors {
		for row := 0; row < rows; row++ {
			var want float32
			for col, value := range vector {
				want += weights[row*cols+col] * value
			}
			if math.Float32bits(got[token][row]) != math.Float32bits(want) {
				t.Fatalf("MatMul token=%d row=%d got=%g want=%g", token, row, got[token][row], want)
			}
		}
	}
	inputScratch := make([]float32, len(vectors)*cols)
	nativeScratch := make([]float32, len(vectors)*rows)
	dst := make([]float32, len(vectors)*rows)
	for i := range dst {
		dst[i] = -999
	}
	if err := g.MatMulInto("test.weight", vectors, 4, inputScratch, nativeScratch, dst); err != nil {
		t.Fatal(err)
	}
	for token, vector := range vectors {
		for row := 0; row < rows; row++ {
			var want float32
			for col, value := range vector {
				want += weights[row*cols+col] * value
			}
			got := dst[token*rows+row]
			if math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("MatMulInto token=%d row=%d got=%g want=%g", token, row, got, want)
			}
		}
	}
}

func TestMatMulIntoRejectsShortCallerBuffers(t *testing.T) {
	path := writeFloatGGUF(t, 3, 4, []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	vectors := [][]float32{{1, 2, 3, 4}, {4, 3, 2, 1}}
	if err := g.MatMulInto("test.weight", vectors, 1, make([]float32, 7), make([]float32, 6), make([]float32, 6)); err == nil {
		t.Fatal("MatMulInto accepted an undersized input scratch")
	}
	if err := g.MatMulInto("test.weight", vectors, 1, make([]float32, 8), make([]float32, 6), make([]float32, 5)); err == nil {
		t.Fatal("MatMulInto accepted an undersized destination")
	}
}

func TestTensorDataFallbackDoesNotDeadlockWhenMmapUnavailable(t *testing.T) {
	path := writeFloatGGUF(t, 2, 4, []float32{1, 2, 3, 4, 5, 6, 7, 8})
	g, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()

	// Simulate an unsupported filesystem/platform after the one-shot map probe.
	g.mapAttempted = true
	g.mapped = nil
	g.packedLimit = 1 << 20

	got := make(chan []byte, 1)
	errCh := make(chan error, 1)
	go func() {
		data, readErr := g.TensorData("test.weight")
		got <- data
		errCh <- readErr
	}()
	select {
	case data := <-got:
		if readErr := <-errCh; readErr != nil {
			t.Fatal(readErr)
		}
		if len(data) != 2*4*4 {
			t.Fatalf("TensorData returned %d bytes, want %d", len(data), 2*4*4)
		}
		want := make([]byte, 2*4*4)
		for i, value := range []float32{1, 2, 3, 4, 5, 6, 7, 8} {
			binary.LittleEndian.PutUint32(want[i*4:], math.Float32bits(value))
		}
		if !bytes.Equal(data, want) {
			t.Fatalf("fallback TensorData bytes differ: got %x want %x", data, want)
		}
		cached, readErr := g.TensorData("test.weight")
		if readErr != nil || len(cached) == 0 || &cached[0] != &data[0] {
			t.Fatalf("fallback cache was not reused: len=%d err=%v", len(cached), readErr)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("TensorData deadlocked when mmap was unavailable")
	}
}

func TestTensorBytesRejectsEncodedSizeOverflow(t *testing.T) {
	if _, _, err := tensorBytes(Tensor{Shape: []uint64{math.MaxUint64}, Type: 0}); err == nil {
		t.Fatal("tensorBytes accepted a byte-size multiplication overflow")
	}
}

func TestCheckedIntProductRejectsOverflow(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	if _, err := checkedIntProduct(maxInt, 2); err == nil {
		t.Fatal("checkedIntProduct accepted an overflowing product")
	}
	if got, err := checkedIntProduct(7, 9); err != nil || got != 63 {
		t.Fatalf("checkedIntProduct(7,9)=%d err=%v", got, err)
	}
}

func TestMetadataArrayRejectsImpossibleDeclaredLengthBeforeAllocation(t *testing.T) {
	var payload bytes.Buffer
	_ = binary.Write(&payload, binary.LittleEndian, uint32(stringType))
	_ = binary.Write(&payload, binary.LittleEndian, uint64(1_000_001))
	path := filepath.Join(t.TempDir(), "metadata-array.bin")
	if err := os.WriteFile(path, payload.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	r := &reader{f: f, size: int64(payload.Len())}
	if _, err := r.value(arrayType); err == nil {
		t.Fatal("reader accepted an array length larger than the metadata limit")
	}
}

func TestMetadataArrayRejectsNestedArrays(t *testing.T) {
	var payload bytes.Buffer
	_ = binary.Write(&payload, binary.LittleEndian, uint32(arrayType))
	_ = binary.Write(&payload, binary.LittleEndian, uint64(1))
	_ = binary.Write(&payload, binary.LittleEndian, uint32(uint32Type))
	_ = binary.Write(&payload, binary.LittleEndian, uint64(1))
	_ = binary.Write(&payload, binary.LittleEndian, uint32(7))
	path := filepath.Join(t.TempDir(), "nested-metadata-array.bin")
	if err := os.WriteFile(path, payload.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	r := &reader{f: f, size: int64(payload.Len())}
	if _, err := r.value(arrayType); err == nil {
		t.Fatal("reader accepted a nested metadata array")
	}
}

func TestOpenRejectsExcessiveTensorCountBeforeAllocation(t *testing.T) {
	var payload bytes.Buffer
	payload.WriteString("GGUF")
	_ = binary.Write(&payload, binary.LittleEndian, uint32(3))
	_ = binary.Write(&payload, binary.LittleEndian, uint64(100_001))
	_ = binary.Write(&payload, binary.LittleEndian, uint64(0))
	path := filepath.Join(t.TempDir(), "excessive-tensors.gguf")
	if err := os.WriteFile(path, payload.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(path); err == nil {
		t.Fatal("Open accepted an excessive tensor count in a tiny file")
	}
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
	if runtime.GOOS == "windows" || runtime.GOOS == "linux" || runtime.GOOS == "darwin" {
		if len(g.mapped) == 0 {
			t.Fatal("expected a read-only memory-mapped GGUF file on this platform")
		}
	}
	if len(g.mapped) > 0 {
		offset := int(g.Tensors["test.weight"].Offset)
		if &packedA[0] != &g.mapped[offset] {
			t.Fatal("TensorData copied bytes instead of returning the mapped GGUF view")
		}
	}
	got, err := g.MatVec("test.weight", []float32{2, 3}, 2)
	if err != nil {
		t.Fatal(err)
	}
	into := []float32{-100, -100}
	if err := g.MatVecInto("test.weight", []float32{2, 3}, 2, into); err != nil {
		t.Fatal(err)
	}
	want := []float32{8, 18}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-6 || math.Float32bits(into[i]) != math.Float32bits(got[i]) {
			t.Fatalf("got %v want %v", got, want)
		}
	}
	if err := g.MatVecInto("test.weight", []float32{2, 3}, 2, []float32{0}); err == nil {
		t.Fatal("MatVecInto accepted a destination with the wrong length")
	}
	batched, err := g.MatMul("test.weight", [][]float32{{2, 3}, {-1, 4}}, 2)
	if err != nil {
		t.Fatal(err)
	}
	batchedWant := [][]float32{{8, 18}, {7, 13}}
	for token := range batchedWant {
		if cap(batched[token]) != len(batched[token]) {
			t.Fatalf("MatMul row %d exposes adjacent-row capacity: len=%d cap=%d", token, len(batched[token]), cap(batched[token]))
		}
		for row := range batchedWant[token] {
			if math.Abs(float64(batched[token][row]-batchedWant[token][row])) > 1e-6 {
				t.Fatalf("MatMul[%d][%d]=%v want %v", token, row, batched[token][row], batchedWant[token][row])
			}
		}
	}
}
