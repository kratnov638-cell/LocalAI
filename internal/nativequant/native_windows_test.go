//go:build windows && amd64

package nativequant_test

import (
	"encoding/binary"
	"math"
	"os"
	"testing"

	"localai/internal/gguf"
	"localai/internal/hwprofile"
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
	raw2 := append(append([]byte(nil), raw...), raw...)
	dst := []float32{-999, -999}
	used, err := nativequant.MatVecInto(raw2, x, dst, 2, 32, 8, 2)
	if err != nil || !used {
		t.Fatalf("native Q8_0 multi-row MatVecInto: used=%t err=%v", used, err)
	}
	if math.Float32bits(dst[0]) != math.Float32bits(want) || math.Float32bits(dst[1]) != math.Float32bits(want) {
		t.Fatalf("native Q8_0 MatVecInto did not overwrite both rows: %v want [%v %v]", dst, want, want)
	}
}

func TestNativeMatVecIntoRejectsIntegerSizeOverflow(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	cols := maxInt - maxInt%32
	if _, err := nativequant.MatVecInto(nil, nil, nil, maxInt, cols, 2, 1); err == nil {
		t.Fatal("MatVecInto accepted an overflowing native buffer size")
	}
}

func TestNativeMatMulRejectsIntegerSizeOverflow(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	if _, _, err := nativequant.MatMul(nil, nil, maxInt, 32, maxInt, 2, 1); err == nil {
		t.Fatal("MatMul accepted an overflowing native buffer size")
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
	nativeOut := []float32{-999, -999, -999, -999}
	dst := []float32{-999, -999, -999, -999}
	used, err := nativequant.MatMulInto(raw, x, 2, 32, 2, 8, 1, nativeOut, dst)
	if err != nil || !used {
		t.Fatalf("native Q8_0 MatMulInto: used=%t err=%v", used, err)
	}
	for i := range got {
		if math.Float32bits(dst[i]) != math.Float32bits(got[i]) {
			t.Fatalf("native Q8_0 MatMulInto[%d]=%v MatMul=%v", i, dst[i], got[i])
		}
	}
}

func TestNativeMatMulIntoRejectsIntegerSizeOverflow(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	if _, err := nativequant.MatMulInto(nil, nil, maxInt, 32, maxInt, 2, 1, nil, nil); err == nil {
		t.Fatal("MatMulInto accepted an overflowing native buffer size")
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
			into := []float32{-123}
			used, err := nativequant.MatVecInto(raw, x, into, 1, tt.cols, tt.typ, 1)
			if err != nil || !used {
				t.Fatalf("native %s MatVecInto: used=%t err=%v", tt.name, used, err)
			}
			if math.Float32bits(into[0]) != math.Float32bits(got[0]) {
				t.Fatalf("native %s MatVecInto=%v MatVec=%v", tt.name, into, got)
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
			nativeOut := []float32{-999, -999}
			dst := []float32{-999, -999}
			used, err = nativequant.MatMulInto(raw, vectors, 1, tt.cols, 2, tt.typ, 1, nativeOut, dst)
			if err != nil || !used {
				t.Fatalf("native %s MatMulInto: used=%t err=%v", tt.name, used, err)
			}
			for i := range batched {
				if math.Float32bits(dst[i]) != math.Float32bits(batched[i]) {
					t.Fatalf("native %s MatMulInto[%d]=%v MatMul=%v", tt.name, i, dst[i], batched[i])
				}
			}
		})
	}
}

func TestV7MatVecManyMatchesRepeatedMatVecBitwise(t *testing.T) {
	if nativequant.NativeDLLVersion() != "v7" {
		t.Skipf("native v7 DLL is not selected: %v", nativequant.Status())
	}
	tests := []struct {
		name string
		typ  uint32
		cols int
		bpb  int
	}{
		{"Q4_0", 2, 64, 18},
		{"Q8_0", 8, 64, 34},
		{"Q4_K", 12, 512, 144},
		{"Q5_K", 13, 512, 176},
		{"Q6_K", 14, 512, 210},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			const rows, tokens = 256, 5
			tt.cols = 2048
			blockSize := 32
			if tt.typ == 12 || tt.typ == 13 || tt.typ == 14 {
				blockSize = 256
			}
			raw := make([]byte, rows*(tt.cols/blockSize*tt.bpb))
			rowBytes := len(raw) / rows
			for row := 0; row < rows; row++ {
				for i := 0; i < rowBytes; i++ {
					raw[row*rowBytes+i] = byte((i*37 + row*19 + 11) & 0xff)
				}
				for off := 0; off < rowBytes; off += tt.bpb {
					binary.LittleEndian.PutUint16(raw[row*rowBytes+off:], 0x3800) // d = 0.5
					if tt.typ == 12 || tt.typ == 13 {
						for i := 0; i < 8; i++ {
							raw[row*rowBytes+off+4+i] = 1
						}
					}
					if tt.typ == 14 {
						for i := 0; i < 16; i++ {
							raw[row*rowBytes+off+192+i] = 1
						}
						binary.LittleEndian.PutUint16(raw[row*rowBytes+off+208:], 0x3800)
					}
				}
			}
			vectors := make([]float32, tokens*tt.cols)
			for i := range vectors {
				vectors[i] = float32((i*13)%101-50) / 37
			}
			for _, threads := range []int{1, 2, 4, 7, 8} {
				nativeOut := make([]float32, rows*tokens)
				dst := make([]float32, rows*tokens)
				for i := range nativeOut {
					nativeOut[i], dst[i] = -999, -999
				}
				used, err := nativequant.MatVecManyInto(raw, vectors, rows, tt.cols, tokens, tt.typ, threads, nativeOut, dst)
				if err != nil || !used {
					t.Fatalf("MatVecManyInto threads=%d: used=%v err=%v", threads, used, err)
				}
				for token := 0; token < tokens; token++ {
					want := make([]float32, rows)
					used, err := nativequant.MatVecInto(raw, vectors[token*tt.cols:(token+1)*tt.cols], want, rows, tt.cols, tt.typ, threads)
					if err != nil || !used {
						t.Fatalf("reference MatVec token=%d threads=%d: used=%v err=%v", token, threads, used, err)
					}
					for row := 0; row < rows; row++ {
						got := dst[token*rows+row]
						if math.Float32bits(got) != math.Float32bits(want[row]) {
							t.Fatalf("threads=%d token=%d row=%d MatVecMany=%g repeated MatVec=%g", threads, token, row, got, want[row])
						}
					}
				}
			}
		})
	}
}

func TestNativeWorkerAffinityAndCapacity(t *testing.T) {
	version := nativequant.NativeDLLVersion()
	if version != "v6" && version != "v7" {
		t.Skipf("native v6/v7 DLL is not selected: %v", nativequant.Status())
	}
	const cols = 2048
	capacity := nativequant.NativeMaxThreads()
	rowBytes := cols / 32 * 34
	x := make([]float32, cols)
	for i := range x {
		x[i] = 1
	}
	makeRaw := func(rows int) []byte {
		raw := make([]byte, rows*rowBytes)
		for row := 0; row < rows; row++ {
			for block := 0; block < cols/32; block++ {
				base := row*rowBytes + block*34
				binary.LittleEndian.PutUint16(raw[base:], 0x3800) // d = 0.5
				for col := 0; col < 32; col++ {
					raw[base+2+col] = 1
				}
			}
		}
		return raw
	}
	// The first matrix uses only a small fraction of the pool. The following
	// larger matrix must still be able to activate the full processor capacity.
	initialMatVecWorkers, initialMatMulWorkers := nativequant.NativePoolWorkerCounts()
	smallRaw := makeRaw(128)
	if small, ok, err := nativequant.MatVec(smallRaw, x, 128, cols, 8, 2); err != nil || !ok {
		t.Fatalf("small v6 matvec failed: used=%v err=%v", ok, err)
	} else if math.Abs(float64(small[0]-float32(cols)/2)) > 1e-3 {
		t.Fatalf("small matvec result %.6f, want %d", small[0], cols/2)
	}
	if matvecWorkers, _ := nativequant.NativePoolWorkerCounts(); matvecWorkers != max(uint32(1), initialMatVecWorkers) {
		t.Fatalf("2-worker small matvec left %d background workers, want %d", matvecWorkers, max(uint32(1), initialMatVecWorkers))
	}
	rows := max(256, capacity*50)
	raw := makeRaw(rows)
	if topologyCount := hwprofile.AvailableLogicalCPUs(); capacity != topologyCount {
		t.Fatalf("native processor enumeration=%d, Go verified topology=%d", capacity, topologyCount)
	}
	got, ok, err := nativequant.MatVec(raw, x, rows, cols, 8, capacity)
	if err != nil {
		t.Fatal(err)
	}
	if !ok {
		t.Fatal("v6 matvec was not used")
	}
	for row, value := range got {
		if math.Abs(float64(value-float32(cols)/2)) > 1e-3 {
			t.Fatalf("row %d: got %.7f want %d", row, value, cols/2)
		}
	}
	if matvecWorkers, _ := nativequant.NativePoolWorkerCounts(); matvecWorkers != uint32(capacity-1) {
		t.Fatalf("matvec pool grew to %d workers, want %d", matvecWorkers, capacity-1)
	}
	smallVectors := make([]float32, cols)
	for col := range smallVectors {
		smallVectors[col] = 1
	}
	if smallBatch, used, err := nativequant.MatMul(smallRaw, smallVectors, 128, cols, 1, 8, 2); err != nil || !used {
		t.Fatalf("small v6 matmul failed: used=%v err=%v", used, err)
	} else if math.Abs(float64(smallBatch[0]-float32(cols)/2)) > 1e-3 {
		t.Fatalf("small matmul result %.6f, want %d", smallBatch[0], cols/2)
	}
	if _, matmulWorkers := nativequant.NativePoolWorkerCounts(); matmulWorkers != max(uint32(1), initialMatMulWorkers) {
		t.Fatalf("2-worker small matmul left %d background workers, want %d", matmulWorkers, max(uint32(1), initialMatMulWorkers))
	}
	vectors := make([]float32, 2*cols)
	for col := 0; col < cols; col++ {
		vectors[col] = 1
		vectors[cols+col] = 2
	}
	batched, used, err := nativequant.MatMul(raw, vectors, rows, cols, 2, 8, capacity)
	if err != nil {
		t.Fatal(err)
	}
	if !used {
		t.Fatal("v6 matmul was not used")
	}
	for row := 0; row < rows; row++ {
		if math.Abs(float64(batched[row]-float32(cols)/2)) > 1e-3 || math.Abs(float64(batched[rows+row]-float32(cols))) > 1e-3 {
			t.Fatalf("matmul row %d: got [%.7f %.7f] want [%d %d]", row, batched[row], batched[rows+row], cols/2, cols)
		}
	}
	if _, matmulWorkers := nativequant.NativePoolWorkerCounts(); matmulWorkers != uint32(capacity-1) {
		t.Fatalf("matmul pool grew to %d workers, want %d", matmulWorkers, capacity-1)
	}
	if version == "v7" {
		nativeOut := make([]float32, rows*2)
		dst := make([]float32, rows*2)
		used, err := nativequant.MatVecManyInto(raw, vectors, rows, cols, 2, 8, capacity, nativeOut, dst)
		if err != nil || !used {
			t.Fatalf("v7 MatVecManyInto failed: used=%v err=%v", used, err)
		}
		for row := 0; row < rows; row++ {
			if math.Float32bits(dst[row]) != math.Float32bits(batched[row]) || math.Float32bits(dst[rows+row]) != math.Float32bits(batched[rows+row]) {
				t.Fatalf("v7 MatVecMany row %d differs from MatVec reference: got [%g %g] want [%g %g]", row, dst[row], dst[rows+row], batched[row], batched[rows+row])
			}
		}
	}
	attempted, succeeded, failed := nativequant.NativeAffinityStats()
	if nativequant.NativeProcessorGroups() > 1 && attempted < uint32(2*capacity) {
		t.Fatalf("affinity assignments=%d, want at least caller + %d workers in both pools", attempted, 2*capacity-2)
	}
	if nativequant.NativeProcessorGroups() <= 1 && attempted != 0 {
		t.Fatalf("single-group topology should retain scheduler defaults; got %d affinity attempts", attempted)
	}
	if succeeded+failed < attempted {
		t.Fatalf("affinity accounting incomplete: attempted=%d succeeded=%d failed=%d", attempted, succeeded, failed)
	}
	t.Logf("native=%s capacity=%d affinity attempted=%d succeeded=%d failed=%d", version, capacity, attempted, succeeded, failed)
}

func TestNativeWorkersRespectVerifiedTopologyAndOverride(t *testing.T) {
	if err := nativequant.Status(); err != nil {
		t.Skipf("native DLL unavailable: %v", err)
	}
	capacity := nativequant.NativeMaxThreads()
	usable := hwprofile.WorkerLimit()
	want := min(capacity, usable)
	if got := nativequant.NativeWorkers(capacity + 1); got != want {
		t.Fatalf("NativeWorkers(%d)=%d, want verified limit %d", capacity+1, got, want)
	}
	t.Setenv("LOCALAI_CPU_THREADS", "2")
	want = min(2, min(capacity, usable))
	if got := nativequant.NativeWorkers(0); got != want {
		t.Fatalf("NativeWorkers(0) with LOCALAI_CPU_THREADS=2 is %d, want %d", got, want)
	}
}

func TestNativeIntoZeroAllocs(t *testing.T) {
	if err := nativequant.Status(); err != nil {
		t.Skipf("native DLL unavailable: %v", err)
	}
	raw := make([]byte, 2*34)
	binary.LittleEndian.PutUint16(raw[0:], 0x3800)
	binary.LittleEndian.PutUint16(raw[34:], 0x3800)
	x := make([]float32, 32)
	dst := make([]float32, 2)
	if allocs := testing.AllocsPerRun(100, func() {
		used, err := nativequant.MatVecInto(raw, x, dst, 2, 32, 8, 1)
		if err != nil || !used {
			t.Fatalf("MatVecInto: used=%v err=%v", used, err)
		}
	}); allocs != 0 {
		t.Fatalf("MatVecInto AllocsPerRun=%v, want 0", allocs)
	}
	vectors := make([]float32, 2*32)
	nativeOut := make([]float32, 2*2)
	batchDst := make([]float32, 2*2)
	if allocs := testing.AllocsPerRun(100, func() {
		used, err := nativequant.MatMulInto(raw, vectors, 2, 32, 2, 8, 1, nativeOut, batchDst)
		if err != nil || !used {
			t.Fatalf("MatMulInto: used=%v err=%v", used, err)
		}
	}); allocs != 0 {
		t.Fatalf("MatMulInto AllocsPerRun=%v, want 0", allocs)
	}
	if nativequant.NativeDLLVersion() == "v7" {
		if allocs := testing.AllocsPerRun(100, func() {
			used, err := nativequant.MatVecManyInto(raw, vectors, 2, 32, 2, 8, 1, nativeOut, batchDst)
			if err != nil || !used {
				t.Fatalf("MatVecManyInto: used=%v err=%v", used, err)
			}
		}); allocs != 0 {
			t.Fatalf("MatVecManyInto AllocsPerRun=%v, want 0", allocs)
		}
	}
}

func TestQuantizedMatVecNumericalAccuracyReport(t *testing.T) {
	if err := nativequant.Status(); err != nil {
		t.Skipf("native DLL unavailable: %v", err)
	}
	eval := func(label string, raw []byte, rows, cols int, typ uint32, maxRelRMSE float64) {
		t.Helper()
		w32, err := gguf.Dequantize(raw, typ, rows*cols)
		if err != nil {
			t.Fatal(err)
		}
		x := make([]float32, cols)
		for i := range x {
			v := float32(math.Sin(float64(i)*0.371) + 0.35*math.Cos(float64(i)*1.13))
			if i%127 == 0 {
				v *= 6.5
			}
			x[i] = v
		}
		got := make([]float32, rows)
		used, err := nativequant.MatVecInto(raw, x, got, rows, cols, typ, 8)
		if err != nil || !used {
			t.Fatalf("%s MatVecInto: used=%v err=%v", label, used, err)
		}
		var sumSq, sumRefSq, maxAbs float64
		for r := 0; r < rows; r++ {
			var ref64 float64
			rowOff := r * cols
			for c := 0; c < cols; c++ {
				ref64 += float64(w32[rowOff+c]) * float64(x[c])
			}
			diff := float64(got[r]) - ref64
			if math.Abs(diff) > maxAbs {
				maxAbs = math.Abs(diff)
			}
			sumSq += diff * diff
			sumRefSq += ref64 * ref64
		}
		rmse := math.Sqrt(sumSq / float64(rows))
		relRMSE := rmse / (math.Sqrt(sumRefSq/float64(rows)) + 1e-30)
		t.Logf("%-28s | typ=%2d (%4dx%4d) | RMSE=%.8f | RelRMSE=%.8f | MaxAbs=%.8f",
			label, typ, rows, cols, rmse, relRMSE, maxAbs)
		if relRMSE > maxRelRMSE {
			t.Fatalf("%s RelRMSE=%.8f exceeds threshold %.8f", label, relRMSE, maxRelRMSE)
		}
	}

	makeSyntheticK := func(rows, cols, bpb int) []byte {
		blocks := cols / 256
		raw := make([]byte, rows*blocks*bpb)
		for r := 0; r < rows; r++ {
			for b := 0; b < blocks; b++ {
				off := (r*blocks + b) * bpb
				binary.LittleEndian.PutUint16(raw[off:], 0x2e00)   // d ~ 0.09375
				binary.LittleEndian.PutUint16(raw[off+2:], 0x2b00) // dm ~ 0.0546875
				for i := 4; i < bpb; i++ {
					raw[off+i] = byte((r*31 + b*17 + i*53 + 7) & 0xff)
				}
			}
		}
		return raw
	}
	eval("synthetic.q4_k", makeSyntheticK(256, 4096, 144), 256, 4096, 12, 0.02)
	eval("synthetic.q5_k", makeSyntheticK(256, 4096, 176), 256, 4096, 13, 0.02)

	if qwenPath := os.Getenv("LOCALAI_TEST_QWEN_GGUF"); qwenPath != "" {
		g, err := gguf.Open(qwenPath)
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		for _, name := range []string{"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.1.attn_qkv.weight"} {
			info, ok := g.Tensors[name]
			if !ok || len(info.Shape) != 2 {
				continue
			}
			raw, err := g.TensorData(name)
			if err != nil {
				continue
			}
			rows := int(info.Shape[0])
			cols := int(info.Shape[1])
			if rows > 512 {
				rowBytes := len(raw) / rows
				rows = 512
				raw = raw[:rows*rowBytes]
			}
			eval(name, raw, rows, cols, info.Type, 0.02)
		}
	}
}
