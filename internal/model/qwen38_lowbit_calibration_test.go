package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"localai/internal/experimental/lowbit"
	"localai/internal/experimental/lowbitnative"
	"localai/internal/gguf"
	"localai/internal/nativequant"
	"localai/internal/tokenizer"
)

// TestQwen38LowbitRealActivationCalibration is an opt-in, read-only quality
// probe for the installed Qwen3.8 Q4_K_M and abliterated Q4_K_M variants. It
// captures real decode activations, then compares bounded matrix row windows
// against the native-v7 baseline. It never modifies the source GGUF.
func TestQwen38LowbitRealActivationCalibration(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_LOWBIT_CALIBRATION") != "1" {
		t.Skip("set LOCALAI_QWEN38_LOWBIT_CALIBRATION=1 to run real Qwen3.8 calibration")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name the exact Qwen3.8 GGUF")
	}
	if nativequant.NativeDLLVersion() != "v7" {
		t.Fatalf("calibration requires native v7 baseline, selected DLL=%q", nativequant.NativeDLLVersion())
	}
	useQ4KQ15Candidate := os.Getenv("LOCALAI_QWEN38_Q4K_Q15_CANDIDATE") == "1"
	if useQ4KQ15Candidate {
		if err := lowbitnative.Status(); err != nil {
			t.Fatalf("explicit ABI v8 Q4_K Q15 candidate unavailable: %v", err)
		}
		if lowbitnative.ABIVersion() != 8 {
			t.Fatalf("experimental candidate ABI=%d, want 8", lowbitnative.ABIVersion())
		}
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if arch, _ := g.Metadata["general.architecture"].(string); arch != "qwen35" {
		t.Fatalf("target %q is not one of the installed Qwen3.8 GGUFs (architecture=%q)", path, arch)
	}
	if name, _ := g.Metadata["general.name"].(string); !strings.HasPrefix(name, "Qwen3.8 9B") {
		t.Fatalf("unexpected model name %q", name)
	}
	if tensor, ok := g.Tensors["blk.0.attn_qkv.weight"]; ok && tensor.Type == 8 {
		t.Skip("Q8_0 uses raw float activations in native v7; Affine3/4 calibration is only for the Q4_K/Q6_K variants")
	}

	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("encode fixed calibration prompt: tokens=%d err=%v", len(prompt), err)
	}
	d, err := NewQwen35(g, len(prompt)+40)
	if err != nil {
		t.Fatal(err)
	}
	names := []string{"blk.0.attn_qkv.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"}
	wantTypes := map[string]uint32{
		"blk.0.attn_qkv.weight": 14, // Q6_K
		"blk.0.ffn_gate.weight": 12, // Q4_K
		"blk.0.ffn_down.weight": 14, // Q6_K
	}
	for _, name := range names {
		tensor, ok := g.Tensors[name]
		if !ok || tensor.Type != wantTypes[name] || len(tensor.Shape) != 2 {
			t.Fatalf("%s: expected matrix type=%d, got present=%t type=%d shape=%v", name, wantTypes[name], ok, tensor.Type, tensor.Shape)
		}
	}
	captured := make(map[string][][]float32, len(names)+1)
	d.projectionObserver = qwen35LowbitProjectionObserver(captured, qwen35LowbitCaptureLimit)
	if err := d.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, 32); err != nil {
		t.Fatalf("greedy Qwen3.8 calibration generation: %v", err)
	}
	if d.LastGenerated() < 24 {
		t.Fatalf("calibration generation produced only %d tokens, want at least 24", d.LastGenerated())
	}
	for _, name := range names {
		if len(captured[name]) < 24 {
			t.Fatalf("captured only %d decode activations for %s", len(captured[name]), name)
		}
	}
	if len(captured["output.weight"]) != 31 {
		t.Fatalf("captured %d output.weight activations, want 31", len(captured["output.weight"]))
	}
	t.Logf("QWEN38_REAL_ACTIVATIONS target=%q generated_tokens=%d native=v7", path, d.LastGenerated())

	for _, name := range names {
		tensor := g.Tensors[name]
		rows, cols := int(tensor.Shape[0]), int(tensor.Shape[1])
		block, blockBytes, layoutErr := gguf.BlockLayout(tensor.Type)
		if layoutErr != nil || uint64(cols)%block != 0 {
			t.Fatalf("%s invalid GGUF block layout: block=%d bytes=%d err=%v", name, block, blockBytes, layoutErr)
		}
		rowBytes := uint64(cols) / block * blockBytes
		windows, windowErr := qwen35LowbitOutputHeadWindows(uint64(rows), rowBytes, 1024)
		if windowErr != nil {
			t.Fatalf("%s row windows: %v", name, windowErr)
		}
		evalVectors, evalIndices, vectorErr := qwen35LowbitEvenlySpacedVectors(captured[name], 4)
		if vectorErr != nil {
			t.Fatalf("%s activation selection: %v", name, vectorErr)
		}
		for windowIndex, window := range windows {
			if window.ByteLength > uint64(int(^uint(0)>>1)) || window.RowCount > uint64(int(^uint(0)>>1))/uint64(cols) {
				t.Fatalf("%s window %d exceeds platform limits", name, windowIndex)
			}
			raw := make([]byte, int(window.ByteLength))
			if err := g.ReadAt(name, window.ByteOffset, raw); err != nil {
				t.Fatalf("%s read rows [%d,%d): %v", name, window.StartRow, window.StartRow+window.RowCount, err)
			}
			source, err := gguf.Dequantize(raw, tensor.Type, int(window.RowCount)*cols)
			if err != nil {
				t.Fatalf("%s dequantize window %d: %v", name, windowIndex, err)
			}
			mode := lowbit.ActivationQ15Group16
			encoder := lowbit.EncodeAffine4_64
			decoder := lowbit.DecodeAffine4_64
			matvec := lowbit.MatVecAffine4_64
			format := "Affine4_64/4.5bpw"
			if tensor.Type == 12 {
				mode = lowbit.ActivationQ8Group32
				encoder = lowbit.EncodeAffine3_32
				decoder = lowbit.DecodeAffine3_32
				matvec = lowbit.MatVecAffine3_32
				format = "Affine3_32/4bpw"
			}
			packed, err := encoder(source)
			if err != nil {
				t.Fatalf("%s encode %s window %d: %v", name, format, windowIndex, err)
			}
			decoded, err := decoder(packed)
			if err != nil {
				t.Fatalf("%s decode %s window %d: %v", name, format, windowIndex, err)
			}
			weightMetrics := qwen35LowbitCompare(source, decoded)
			t.Logf("QWEN38_WEIGHT_WINDOW tensor=%s window=%d start_row=%d rows=%d format=%s rmse=%.8g max_abs=%.8g cosine=%.9f", name, windowIndex, window.StartRow, window.RowCount, format, weightMetrics.RMSE, weightMetrics.MaxAbs, weightMetrics.Cosine)
			for vectorIndex, vector := range evalVectors {
				baseline := make([]float32, int(window.RowCount))
				used, err := nativequant.MatVecInto(raw, vector, baseline, int(window.RowCount), cols, tensor.Type, 0)
				if err != nil || !used {
					t.Fatalf("%s native-v7 baseline window=%d vector=%d used=%t err=%v", name, windowIndex, vectorIndex, used, err)
				}
				// Compare production v7 against the scalar FP32 dot of the
				// exact GGUF-dequantized weights and captured model activation.
				// This isolates v7's activation quantization/reduction error;
				// candidate-vs-v7 parity alone cannot establish reference fidelity.
				reference := make([]float32, int(window.RowCount))
				for row := range reference {
					var sum float32
					base := row * cols
					for col, value := range vector {
						sum += source[base+col] * value
					}
					reference[row] = sum
				}
				referenceMetrics := qwen35LowbitCompare(reference, baseline)
				t.Logf("QWEN38_V7_VS_FP32 tensor=%s window=%d start_row=%d activation=%d rmse=%.8g max_abs=%.8g cosine=%.9f fp32_argmax=%d v7_argmax=%d", name, windowIndex, window.StartRow, evalIndices[vectorIndex], referenceMetrics.RMSE, referenceMetrics.MaxAbs, referenceMetrics.Cosine, qwen38Argmax(reference), qwen38Argmax(baseline))
				if tensor.Type == 12 {
					// Estimate the precision headroom of a Q15 Q4_K kernel using
					// the same dequantized source weights and real activation.
					// This is a float64 diagnostic reference, not a production path.
					q8Ref, simErr := qwen35Q4KMatVecQuantizedReference(raw, int(window.RowCount), cols, vector, lowbit.ActivationQ8Group32)
					if simErr != nil {
						t.Fatalf("%s exact Q8 Q4_K reference: %v", name, simErr)
					}
					q15Ref, simErr := qwen35Q4KMatVecQuantizedReference(raw, int(window.RowCount), cols, vector, lowbit.ActivationQ15Group16)
					if simErr != nil {
						t.Fatalf("%s exact Q15 Q4_K reference: %v", name, simErr)
					}
					nativeVsQ8 := qwen35LowbitCompare(q8Ref, baseline)
					q8VsFP32 := qwen35LowbitCompare(reference, q8Ref)
					q15VsFP32 := qwen35LowbitCompare(reference, q15Ref)
					t.Logf("QWEN38_Q4K_ACTIVATION_PRECISION tensor=%s window=%d activation=%d native_vs_q8_rmse=%.8g native_vs_q8_max_abs=%.8g q8_vs_fp32_rmse=%.8g q8_vs_fp32_max_abs=%.8g q15_vs_fp32_rmse=%.8g q15_vs_fp32_max_abs=%.8g", name, windowIndex, evalIndices[vectorIndex], nativeVsQ8.RMSE, nativeVsQ8.MaxAbs, q8VsFP32.RMSE, q8VsFP32.MaxAbs, q15VsFP32.RMSE, q15VsFP32.MaxAbs)
					if useQ4KQ15Candidate {
						candidate, candidateErr := lowbitnative.MatVecQ4KQ15(raw, int(window.RowCount), cols, vector, 4)
						if candidateErr != nil {
							t.Fatalf("%s ABI v8 Q4_K Q15 candidate window=%d activation=%d: %v", name, windowIndex, evalIndices[vectorIndex], candidateErr)
						}
						candidateVsQ15 := qwen35LowbitCompare(q15Ref, candidate)
						candidateVsFP32 := qwen35LowbitCompare(reference, candidate)
						t.Logf("QWEN38_Q4K_Q15_CANDIDATE tensor=%s window=%d activation=%d candidate_vs_q15_rmse=%.8g candidate_vs_q15_max_abs=%.8g candidate_vs_fp32_rmse=%.8g candidate_vs_fp32_max_abs=%.8g", name, windowIndex, evalIndices[vectorIndex], candidateVsQ15.RMSE, candidateVsQ15.MaxAbs, candidateVsFP32.RMSE, candidateVsFP32.MaxAbs)
					}
				}
				candidate, err := matvec(packed, int(window.RowCount), cols, vector, mode)
				if err != nil {
					t.Fatalf("%s %s MatVec window=%d vector=%d: %v", name, format, windowIndex, vectorIndex, err)
				}
				metrics := qwen35LowbitCompare(baseline, candidate)
				t.Logf("QWEN38_MATVEC_WINDOW tensor=%s window=%d start_row=%d vector_index=%d format=%s vs_native_v7 rmse=%.8g max_abs=%.8g cosine=%.9f", name, windowIndex, window.StartRow, evalIndices[vectorIndex], format, metrics.RMSE, metrics.MaxAbs, metrics.Cosine)
			}
			packed, decoded, source, raw = nil, nil, nil, nil
			runtime.GC()
		}
	}
	qwen35LowbitCalibrateOutputHead(t, g, captured["output.weight"])
	if os.Getenv("LOCALAI_QWEN38_FULL_OUTPUT_ONLY") == "1" {
		qwen35LowbitFullVocabAffine4(t, g, captured["output.weight"])
	}
}

// TestQwen38Q8Affine4Calibration explores compressing selected Q8_0 matrices
// to 4.5bpw Affine4_64. It deliberately uses the same real decode activations
// and native-v7 baseline as the production path, but only evaluates bounded
// 1024-row windows so the experiment does not materialize full FP32 matrices.
func TestQwen38Q8Affine4Calibration(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_Q8_AFFINE4_CALIBRATION") != "1" {
		t.Skip("set LOCALAI_QWEN38_Q8_AFFINE4_CALIBRATION=1 to calibrate Q8_0→Affine4_64")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name Qwen3.8 Q8_0")
	}
	if nativequant.NativeDLLVersion() != "v7" {
		t.Fatalf("native v7 baseline required, selected=%q", nativequant.NativeDLLVersion())
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if tensor, ok := g.Tensors["blk.0.attn_qkv.weight"]; !ok || tensor.Type != 8 {
		t.Fatalf("target must be Q8_0, present=%t type=%d", ok, tensor.Type)
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("encode calibration prompt: tokens=%d err=%v", len(prompt), err)
	}
	d, err := NewQwen35(g, len(prompt)+40)
	if err != nil {
		t.Fatal(err)
	}
	names := []string{"blk.0.attn_qkv.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.3.attn_q.weight", "blk.3.attn_v.weight", "blk.15.ffn_gate.weight"}
	captured := make(map[string][][]float32, len(names))
	d.projectionObserver = qwen35LowbitProjectionObserver(captured, qwen35LowbitCaptureLimit)
	if err := d.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, 32); err != nil {
		t.Fatalf("Q8_0 calibration decode: %v", err)
	}
	for _, name := range names {
		if len(captured[name]) < 24 {
			t.Fatalf("captured only %d activation vectors for %s", len(captured[name]), name)
		}
		tensor := g.Tensors[name]
		if tensor.Type != 8 || len(tensor.Shape) != 2 {
			t.Fatalf("%s expected Q8_0 matrix, got type=%d shape=%v", name, tensor.Type, tensor.Shape)
		}
		rows, cols := int(tensor.Shape[0]), int(tensor.Shape[1])
		block, blockBytes, layoutErr := gguf.BlockLayout(tensor.Type)
		if layoutErr != nil || uint64(cols)%block != 0 {
			t.Fatalf("%s invalid Q8_0 block layout: %v", name, layoutErr)
		}
		rowBytes := uint64(cols) / block * blockBytes
		windowRows := min(1024, rows)
		startRow := (rows - windowRows) / 2
		rawWindow := make([]byte, int(uint64(windowRows)*rowBytes))
		if err := g.ReadAt(name, uint64(startRow)*rowBytes, rawWindow); err != nil {
			t.Fatalf("%s read calibration window: %v", name, err)
		}
		weights, err := gguf.Dequantize(rawWindow, tensor.Type, windowRows*cols)
		if err != nil {
			t.Fatalf("%s dequantize calibration window: %v", name, err)
		}
		packed, err := lowbit.EncodeAffine4_64(weights)
		if err != nil {
			t.Fatalf("%s encode Affine4_64: %v", name, err)
		}
		vectors, indices, err := qwen35LowbitEvenlySpacedVectors(captured[name], 4)
		if err != nil {
			t.Fatalf("%s select activations: %v", name, err)
		}
		var totalRMSE, minCosine float64
		minCosine = 1
		for i, vector := range vectors {
			baseline := make([]float32, windowRows)
			used, callErr := nativequant.MatVecInto(rawWindow, vector, baseline, windowRows, cols, tensor.Type, 0)
			if callErr != nil || !used {
				t.Fatalf("%s native-v7 baseline used=%t err=%v", name, used, callErr)
			}
			// Q8_0 keeps raw activations in v7, so this comparison measures
			// SIMD/FMA accumulation-order error rather than activation quantization.
			reference := make([]float32, windowRows)
			for row := range reference {
				var sum float32
				base := row * cols
				for col, value := range vector {
					sum += weights[base+col] * value
				}
				reference[row] = sum
			}
			referenceMetrics := qwen35LowbitCompare(reference, baseline)
			t.Logf("QWEN38_Q8_V7_VS_FP32 tensor=%s window_start=%d activation=%d rmse=%.8g max_abs=%.8g cosine=%.9f fp32_argmax=%d v7_argmax=%d", name, startRow, indices[i], referenceMetrics.RMSE, referenceMetrics.MaxAbs, referenceMetrics.Cosine, qwen38Argmax(reference), qwen38Argmax(baseline))
			candidate, candidateErr := lowbit.MatVecAffine4_64(packed, windowRows, cols, vector, lowbit.ActivationQ15Group16)
			if candidateErr != nil {
				t.Fatalf("%s Affine4_64 MatVec: %v", name, candidateErr)
			}
			metrics := qwen35LowbitCompare(baseline, candidate)
			totalRMSE += metrics.RMSE
			if metrics.Cosine < minCosine {
				minCosine = metrics.Cosine
			}
			t.Logf("QWEN38_Q8_AFFINE4 tensor=%s window_start=%d rows=%d activation=%d rmse=%.8g max_abs=%.8g cosine=%.9f", name, startRow, windowRows, indices[i], metrics.RMSE, metrics.MaxAbs, metrics.Cosine)
		}
		t.Logf("QWEN38_Q8_AFFINE4_SUMMARY tensor=%s source=Q8_0 candidate=Affine4_64/4.5bpw packed_bytes=%d source_bytes=%d mean_rmse=%.8g min_cosine=%.9f", name, len(packed), len(rawWindow), totalRMSE/float64(len(vectors)), minCosine)
		runtime.GC()
	}
	// Include the actual Q8_0 vocabulary projection: its numerical drift
	// directly affects logits, unlike the intermediate projections above.
	outputTensor, ok := g.Tensors["output.weight"]
	if !ok || outputTensor.Type != 8 || len(outputTensor.Shape) != 2 {
		t.Fatalf("output.weight must be a Q8_0 matrix, present=%t type=%d shape=%v", ok, outputTensor.Type, outputTensor.Shape)
	}
	outputRows, outputCols := int(outputTensor.Shape[0]), int(outputTensor.Shape[1])
	outputBlock, outputBlockBytes, outputLayoutErr := gguf.BlockLayout(outputTensor.Type)
	if outputLayoutErr != nil || uint64(outputCols)%outputBlock != 0 {
		t.Fatalf("output.weight invalid Q8_0 block layout: %v", outputLayoutErr)
	}
	outputRowBytes := uint64(outputCols) / outputBlock * outputBlockBytes
	outputWindows, outputWindowErr := qwen35LowbitOutputHeadWindows(uint64(outputRows), outputRowBytes, 1024)
	if outputWindowErr != nil {
		t.Fatalf("output.weight sample windows: %v", outputWindowErr)
	}
	outputVectors, outputIndices, outputVectorErr := qwen35LowbitEvenlySpacedVectors(captured["output.weight"], 4)
	if outputVectorErr != nil {
		t.Fatalf("output.weight activation selection: %v", outputVectorErr)
	}
	for windowIndex, window := range outputWindows {
		raw := make([]byte, int(window.ByteLength))
		if err := g.ReadAt("output.weight", window.ByteOffset, raw); err != nil {
			t.Fatalf("output.weight read window %d: %v", windowIndex, err)
		}
		weights, err := gguf.Dequantize(raw, outputTensor.Type, int(window.RowCount)*outputCols)
		if err != nil {
			t.Fatalf("output.weight dequantize window %d: %v", windowIndex, err)
		}
		for vectorIndex, vector := range outputVectors {
			baseline := make([]float32, int(window.RowCount))
			used, err := nativequant.MatVecInto(raw, vector, baseline, int(window.RowCount), outputCols, outputTensor.Type, 0)
			if err != nil || !used {
				t.Fatalf("output.weight native-v7 window=%d vector=%d used=%t err=%v", windowIndex, vectorIndex, used, err)
			}
			reference := make([]float32, int(window.RowCount))
			for row := range reference {
				var sum float32
				base := row * outputCols
				for col, value := range vector {
					sum += weights[base+col] * value
				}
				reference[row] = sum
			}
			metrics := qwen35LowbitCompare(reference, baseline)
			t.Logf("QWEN38_Q8_OUTPUT_V7_VS_FP32 window=%d start_row=%d activation=%d rmse=%.8g max_abs=%.8g cosine=%.9f fp32_argmax=%d v7_argmax=%d", windowIndex, window.StartRow, outputIndices[vectorIndex], metrics.RMSE, metrics.MaxAbs, metrics.Cosine, qwen38Argmax(reference), qwen38Argmax(baseline))
		}
		runtime.GC()
	}
}

type qwen38LowbitGateSpec struct {
	name    string
	kind    uint32
	affine3 bool
	mode    lowbit.ActivationMode
}

func qwen38LowbitGateSpecs() []qwen38LowbitGateSpec {
	return []qwen38LowbitGateSpec{
		{name: "blk.0.attn_qkv.weight", kind: 14, mode: lowbit.ActivationQ15Group16},
		{name: "blk.0.ffn_gate.weight", kind: 12, affine3: true, mode: lowbit.ActivationQ8Group32},
		{name: "blk.0.ffn_up.weight", kind: 12, affine3: true, mode: lowbit.ActivationQ8Group32},
		{name: "blk.0.ffn_down.weight", kind: 14, mode: lowbit.ActivationQ15Group16},
		{name: "blk.3.attn_q.weight", kind: 12, affine3: true, mode: lowbit.ActivationQ8Group32},
		{name: "blk.3.attn_v.weight", kind: 14, mode: lowbit.ActivationQ15Group16},
		{name: "blk.15.ffn_gate.weight", kind: 12, affine3: true, mode: lowbit.ActivationQ8Group32},
	}
}

// Q8_0 matrices use the same calibrated 4.5bpw format, but keep the Q15
// activation quantizer. This is an independent experiment: the Q8 source path
// remains the v7 baseline unless the complete sequence and speed gates pass.
func qwen38Q8Affine4GateSpecs() []qwen38LowbitGateSpec {
	return []qwen38LowbitGateSpec{
		{name: "blk.0.attn_qkv.weight", kind: 8, mode: lowbit.ActivationQ15Group16},
		{name: "blk.0.ffn_gate.weight", kind: 8, mode: lowbit.ActivationQ15Group16},
		{name: "blk.0.ffn_up.weight", kind: 8, mode: lowbit.ActivationQ15Group16},
		{name: "blk.0.ffn_down.weight", kind: 8, mode: lowbit.ActivationQ15Group16},
		{name: "blk.3.attn_q.weight", kind: 8, mode: lowbit.ActivationQ15Group16},
		{name: "blk.3.attn_v.weight", kind: 8, mode: lowbit.ActivationQ15Group16},
		{name: "blk.15.ffn_gate.weight", kind: 8, mode: lowbit.ActivationQ15Group16},
	}
}

func qwen38LowbitFFNSpecs(g *gguf.File) []qwen35LowbitGateCandidateSpec {
	var specs []qwen35LowbitGateCandidateSpec
	for layer := 0; layer < 32; layer++ {
		for _, projection := range []string{"ffn_gate", "ffn_up", "ffn_down"} {
			name := fmt.Sprintf("blk.%d.%s.weight", layer, projection)
			tensor, ok := g.Tensors[name]
			if !ok {
				continue
			}
			if len(tensor.Shape) != 2 || tensor.Shape[0] > uint64(int(^uint(0)>>1)) || tensor.Shape[1] > uint64(int(^uint(0)>>1)) {
				continue
			}
			switch tensor.Type {
			case 12:
				specs = append(specs, qwen35LowbitGateCandidateSpec{name: name, kind: 12, affine3: true, mode: lowbit.ActivationQ8Group32})
			case 14:
				specs = append(specs, qwen35LowbitGateCandidateSpec{name: name, kind: 14, mode: lowbit.ActivationQ15Group16})
			}
		}
	}
	return specs
}

func qwen38LowbitQ6Specs(g *gguf.File) []qwen35LowbitGateCandidateSpec {
	var specs []qwen35LowbitGateCandidateSpec
	for layer := 0; layer < 32; layer++ {
		prefix := fmt.Sprintf("blk.%d.", layer)
		for name, tensor := range g.Tensors {
			if !strings.HasPrefix(name, prefix) || !strings.HasSuffix(name, ".weight") || tensor.Type != 14 || len(tensor.Shape) != 2 {
				continue
			}
			if tensor.Shape[0] > uint64(int(^uint(0)>>1)) || tensor.Shape[1] > uint64(int(^uint(0)>>1)) {
				continue
			}
			specs = append(specs, qwen35LowbitGateCandidateSpec{name: name, kind: 14, mode: lowbit.ActivationQ15Group16})
		}
	}
	sort.Slice(specs, func(i, j int) bool { return specs[i].name < specs[j].name })
	return specs
}

// qwen38WarmModel removes cold mmap/page-fault bias before comparing v7 and
// v8 timings. It touches the full trunk and output head, then releases the
// temporary runtime so both measured generations start from warm file pages.
func qwen38WarmModel(t *testing.T, g *gguf.File, tok *tokenizer.Tokenizer, prompt []int, maxSeq int) {
	t.Helper()
	warm, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	if err := warm.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, 2); err != nil {
		t.Fatalf("warm-up generation: %v", err)
	}
	warm = nil
	runtime.GC()
}

func qwen38MTPNorm(d *Qwen35, x, weight []float32) ([]float32, error) {
	if len(x) == 0 || len(x) != len(weight) {
		return nil, lowbit.ErrInvalidInput
	}
	var sum float32
	for _, value := range x {
		sum += value * value
	}
	mean := sum / float32(len(x))
	inv := float32(1 / math.Sqrt(float64(mean+float32(d.Epsilon))))
	out := make([]float32, len(x))
	for i := range x {
		// GGUF norm tensors already contain the converted gamma values. Do not
		// apply another +1 here; that would change the exported model weights.
		out[i] = (x[i] * inv) * weight[i]
	}
	return out, nil
}

func TestQwen38MTPNormUsesExportedGammaWithoutAddOne(t *testing.T) {
	d := &Qwen35{Epsilon: 0}
	got, err := qwen38MTPNorm(d, []float32{3, 4}, []float32{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{float32(3 / math.Sqrt(12.5)), float32(8 / math.Sqrt(12.5))}
	assertFloat32BitsEqual(t, "MTP exported gamma norm", want, got)
}

func qwen38MTPForwardStep(d *Qwen35, token int, previousHidden []float32, position int, resetCache, cacheOnly bool) ([]float32, []float32, error) {
	if len(previousHidden) != d.Dim || position < 0 || position >= d.MaxSeq {
		return nil, nil, lowbit.ErrInvalidInput
	}
	const layer = 32
	if len(d.layerPrefixes) == d.Layers {
		d.layerPrefixes = append(d.layerPrefixes, fmt.Sprintf("blk.%d.", layer))
	}
	if len(d.layerPrefixes) <= layer {
		return nil, nil, errors.New("MTP layer prefix is unavailable")
	}
	p := d.layerPrefixes[layer]
	embedding, err := d.row("token_embd.weight", token)
	if err != nil {
		return nil, nil, err
	}
	enorm, err := d.weight(p + "nextn.enorm.weight")
	if err != nil {
		return nil, nil, err
	}
	hnorm, err := d.weight(p + "nextn.hnorm.weight")
	if err != nil {
		return nil, nil, err
	}
	e, err := qwen38MTPNorm(d, embedding, enorm)
	if err != nil {
		return nil, nil, err
	}
	h, err := qwen38MTPNorm(d, previousHidden, hnorm)
	if err != nil {
		return nil, nil, err
	}
	concat := make([]float32, 2*d.Dim)
	// Qwen3.8 MTP stem order is [embedding, hidden].
	copy(concat, e)
	copy(concat[d.Dim:], h)
	x, err := d.mat(p+"nextn.eh_proj.weight", concat)
	if err != nil {
		return nil, nil, err
	}
	if len(x) != d.Dim {
		return nil, nil, fmt.Errorf("MTP eh_proj returned %d values, want %d", len(x), d.Dim)
	}
	// The MTP block owns a separate KV cache. Prefix priming writes shifted
	// prompt tokens at verifier-hidden positions; online drafts continue from
	// the final prompt position. cacheOnly stops after K/V has been populated.
	if resetCache {
		kvWidth := d.KVHeads * d.HeadDim
		d.kCache[layer] = make([]float32, d.MaxSeq*kvWidth)
		d.vCache[layer] = make([]float32, d.MaxSeq*kvWidth)
	}
	if len(d.kCache[layer]) < d.MaxSeq*d.KVHeads*d.HeadDim || len(d.vCache[layer]) < d.MaxSeq*d.KVHeads*d.HeadDim {
		return nil, nil, errors.New("MTP KV cache is unavailable")
	}
	aw, err := d.weight(p + "attn_norm.weight")
	if err != nil {
		return nil, nil, err
	}
	if err := d.normInto(x, aw, d.normScratch); err != nil {
		return nil, nil, err
	}
	branch, err := d.fullAttention(d.normScratch, layer, position)
	if err != nil {
		return nil, nil, err
	}
	if cacheOnly {
		return nil, nil, nil
	}
	for i := range x {
		x[i] += branch[i]
	}
	fn, err := d.weight(p + "post_attention_norm.weight")
	if err != nil {
		return nil, nil, err
	}
	if err := d.normInto(x, fn, d.normScratch); err != nil {
		return nil, nil, err
	}
	gate, err := d.mat(p+"ffn_gate.weight", d.normScratch)
	if err != nil {
		return nil, nil, err
	}
	up, err := d.mat(p+"ffn_up.weight", d.normScratch)
	if err != nil {
		return nil, nil, err
	}
	if len(gate) != len(up) {
		return nil, nil, errors.New("MTP FFN gate/up width mismatch")
	}
	for i := range gate {
		gate[i] = silu32(gate[i]) * up[i]
	}
	down, err := d.mat(p+"ffn_down.weight", gate)
	if err != nil {
		return nil, nil, err
	}
	for i := range x {
		x[i] += down[i]
	}
	shared, err := d.weight(p + "nextn.shared_head_norm.weight")
	if err != nil {
		return nil, nil, err
	}
	if err := d.normInto(x, shared, d.normScratch); err != nil {
		return nil, nil, err
	}
	nextHidden := append([]float32(nil), d.normScratch...)
	logits, err := d.mat("output.weight", d.normScratch)
	return logits, nextHidden, err
}

// qwen38MTPCacheOnly writes the MTP block's K/V row without computing its
// attention output, residual/FFN, final norm, or vocabulary logits. Prefix MTP
// rows are aligned to verifier hidden states, so only the stem and K/V path
// contribute to the private causal cache.
func qwen38MTPCacheOnly(d *Qwen35, token int, previousHidden []float32, position int, resetCache bool) error {
	if len(previousHidden) != d.Dim || position < 0 || position >= d.MaxSeq {
		return lowbit.ErrInvalidInput
	}
	const layer = 32
	if len(d.layerPrefixes) == d.Layers {
		d.layerPrefixes = append(d.layerPrefixes, fmt.Sprintf("blk.%d.", layer))
	}
	if len(d.layerPrefixes) <= layer {
		return errors.New("MTP layer prefix is unavailable")
	}
	p := d.layerPrefixes[layer]
	embedding, err := d.row("token_embd.weight", token)
	if err != nil {
		return err
	}
	enorm, err := d.weight(p + "nextn.enorm.weight")
	if err != nil {
		return err
	}
	hnorm, err := d.weight(p + "nextn.hnorm.weight")
	if err != nil {
		return err
	}
	e, err := qwen38MTPNorm(d, embedding, enorm)
	if err != nil {
		return err
	}
	h, err := qwen38MTPNorm(d, previousHidden, hnorm)
	if err != nil {
		return err
	}
	concat := make([]float32, 2*d.Dim)
	copy(concat, e)
	copy(concat[d.Dim:], h)
	x, err := d.mat(p+"nextn.eh_proj.weight", concat)
	if err != nil {
		return err
	}
	if len(x) != d.Dim {
		return fmt.Errorf("MTP eh_proj returned %d values, want %d", len(x), d.Dim)
	}
	attnNorm, err := d.weight(p + "attn_norm.weight")
	if err != nil {
		return err
	}
	if err := d.normInto(x, attnNorm, d.normScratch); err != nil {
		return err
	}
	k, err := d.mat(p+"attn_k.weight", d.normScratch)
	if err != nil {
		return err
	}
	v, err := d.mat(p+"attn_v.weight", d.normScratch)
	if err != nil {
		return err
	}
	width := d.KVHeads * d.HeadDim
	if len(k) != width || len(v) != width {
		return fmt.Errorf("MTP K/V projection width mismatch: K=%d V=%d want=%d", len(k), len(v), width)
	}
	kNorm, err := d.weight(p + "attn_k_norm.weight")
	if err != nil {
		return err
	}
	for head := 0; head < d.KVHeads; head++ {
		segment := k[head*d.HeadDim : (head+1)*d.HeadDim]
		if err := d.normInPlace(segment, kNorm); err != nil {
			return err
		}
		d.rope(segment, position)
	}
	if resetCache {
		d.kCache[layer] = make([]float32, d.MaxSeq*width)
		d.vCache[layer] = make([]float32, d.MaxSeq*width)
	}
	if len(d.kCache[layer]) < d.MaxSeq*width || len(d.vCache[layer]) < d.MaxSeq*width {
		return errors.New("MTP KV cache is unavailable")
	}
	off := position * width
	copy(d.kCache[layer][off:off+width], k)
	copy(d.vCache[layer][off:off+width], v)
	return nil
}

func qwen38MTPPrimeCache(d *Qwen35, prompt []int, trunkHiddenStates [][]float32) error {
	if len(prompt) != len(trunkHiddenStates) || len(prompt) < 1 {
		return lowbit.ErrInvalidInput
	}
	for position := 0; position < len(prompt)-1; position++ {
		if len(trunkHiddenStates[position]) != d.Dim {
			return lowbit.ErrInvalidInput
		}
		if err := qwen38MTPCacheOnly(d, prompt[position+1], trunkHiddenStates[position], position, position == 0); err != nil {
			return fmt.Errorf("MTP prefix cache position %d: %w", position, err)
		}
	}
	return nil
}

func TestQwen38MTPCacheOnlyMatchesFullKV(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_MTP_CACHE_PARITY") != "1" {
		t.Skip("set LOCALAI_QWEN38_MTP_CACHE_PARITY=1 to compare cache-only and full MTP K/V")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name a Qwen3.8 MTP GGUF")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if _, ok := g.Tensors["blk.32.nextn.eh_proj.weight"]; !ok {
		t.Skip("model has no MTP block")
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("A processor fetches and decodes instructions before executing them.", nil)
	if err != nil || len(prompt) < 3 {
		t.Fatalf("cache parity prompt tokens=%d err=%v", len(prompt), err)
	}
	maxSeq := len(prompt) + 2
	cacheOnly, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	full, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	outputNorm, err := cacheOnly.weight("output_norm.weight")
	if err != nil {
		t.Fatal(err)
	}
	hiddenStates := make([][]float32, len(prompt))
	for position, token := range prompt {
		_, trace, forwardErr := cacheOnly.ForwardTrace(token, position)
		if forwardErr != nil {
			t.Fatalf("cache-only trunk position=%d: %v", position, forwardErr)
		}
		if _, _, forwardErr := full.ForwardTrace(token, position); forwardErr != nil {
			t.Fatalf("full trunk position=%d: %v", position, forwardErr)
		}
		if err := cacheOnly.normInto(trace[len(trace)-1], outputNorm, cacheOnly.normScratch); err != nil {
			t.Fatal(err)
		}
		hiddenStates[position] = append([]float32(nil), cacheOnly.normScratch...)
	}
	for position := 0; position < len(prompt)-1; position++ {
		if err := qwen38MTPCacheOnly(cacheOnly, prompt[position+1], hiddenStates[position], position, position == 0); err != nil {
			t.Fatalf("cache-only MTP position=%d: %v", position, err)
		}
		if _, _, err := qwen38MTPForwardStep(full, prompt[position+1], hiddenStates[position], position, position == 0, true); err != nil {
			t.Fatalf("full MTP cache position=%d: %v", position, err)
		}
	}
	assertFloat32BitsEqual(t, "MTP K cache", cacheOnly.kCache[32], full.kCache[32])
	assertFloat32BitsEqual(t, "MTP V cache", cacheOnly.vCache[32], full.vCache[32])
	width := cacheOnly.KVHeads * cacheOnly.HeadDim
	for position := len(prompt) - 1; position < maxSeq; position++ {
		start, end := position*width, (position+1)*width
		for _, value := range cacheOnly.kCache[32][start:end] {
			if value != 0 {
				t.Fatalf("MTP prefix priming unexpectedly wrote K at position %d; exactly N-1 rows are required", position)
			}
		}
		for _, value := range cacheOnly.vCache[32][start:end] {
			if value != 0 {
				t.Fatalf("MTP prefix priming unexpectedly wrote V at position %d; exactly N-1 rows are required", position)
			}
		}
	}
	t.Logf("QWEN38_MTP_CACHE_PARITY target=%q prefix_tokens=%d rows=%d exact_kv=true", path, len(prompt), len(prompt)-1)
}

func qwen38Argmax(values []float32) int {
	best := 0
	for i := 1; i < len(values); i++ {
		if values[i] > values[best] {
			best = i
		}
	}
	return best
}

// TestQwen38MTPTeacherForcedProbe primes the private MTP KV cache with the
// shifted prompt sequence, then compares one correctly positioned draft step
// against the trunk's next-token distribution. No production Generate path is
// modified.
func TestQwen38MTPTeacherForcedProbe(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_MTP_PROBE") != "1" {
		t.Skip("set LOCALAI_QWEN38_MTP_PROBE=1 to probe the installed Qwen3.8 MTP head")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name the exact Qwen3.8 GGUF")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if nextn, _ := g.Metadata["qwen35.nextn_predict_layers"].(uint32); nextn != 1 {
		if value, ok := g.Metadata["qwen35.nextn_predict_layers"].(uint64); !ok || value != 1 {
			t.Fatalf("expected one MTP block, metadata=%v", g.Metadata["qwen35.nextn_predict_layers"])
		}
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Modern processors execute programs by repeatedly fetching instructions from memory, decoding their operations, and dispatching work to execution units. The control unit coordinates the pipeline, while arithmetic logic units perform integer operations and floating point units handle numerical calculations. Small caches reduce memory latency, branch prediction avoids pipeline stalls, and out-of-order execution keeps available units busy.", nil)
	if err != nil || len(prompt) < 32 {
		t.Fatalf("calibration prompt tokens=%d err=%v", len(prompt), err)
	}
	maxSeq := len(prompt) + 4
	d, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := g.Tensors["blk.32.nextn.eh_proj.weight"]; !ok {
		t.Fatal("MTP eh_proj missing")
	}
	for _, name := range []string{"blk.32.nextn.enorm.weight", "blk.32.nextn.hnorm.weight", "blk.32.nextn.shared_head_norm.weight", "blk.32.attn_norm.weight", "blk.32.post_attention_norm.weight", "output_norm.weight"} {
		w, weightErr := d.weight(name)
		if weightErr != nil {
			t.Fatalf("read norm %s: %v", name, weightErr)
		}
		var sum, minValue, maxValue float64
		minValue, maxValue = math.Inf(1), math.Inf(-1)
		for _, value := range w {
			v := float64(value)
			sum += v
			if v < minValue {
				minValue = v
			}
			if v > maxValue {
				maxValue = v
			}
		}
		t.Logf("QWEN38_MTP_NORM name=%s mean=%.8g min=%.8g max=%.8g", name, sum/float64(len(w)), minValue, maxValue)
	}
	for _, name := range []string{"blk.32.attn_norm.weight", "blk.32.post_attention_norm.weight", "blk.32.attn_q.weight", "blk.32.attn_k.weight", "blk.32.attn_v.weight", "blk.32.attn_output.weight", "blk.32.ffn_gate.weight", "blk.32.ffn_up.weight", "blk.32.ffn_down.weight"} {
		if _, ok := g.Tensors[name]; !ok {
			t.Fatalf("MTP decoder tensor missing: %s", name)
		}
	}
	prefixLengths := []int{8, 16, 32, len(prompt)}
	var agreement int
	for _, prefixLen := range prefixLengths {
		d.Reset()
		outputNorm, normErr := d.weight("output_norm.weight")
		if normErr != nil {
			t.Fatal(normErr)
		}
		trunkHiddenStates := make([][]float32, prefixLen)
		var trunkLogits []float32
		for position, token := range prompt[:prefixLen] {
			logits, trace, forwardErr := d.ForwardTrace(token, position)
			if forwardErr != nil {
				t.Fatalf("trunk prefix=%d position=%d: %v", prefixLen, position, forwardErr)
			}
			trunkLogits = logits
			if len(trace) != d.Layers {
				t.Fatalf("trace layers=%d want=%d", len(trace), d.Layers)
			}
			if normErr = d.normInto(trace[len(trace)-1], outputNorm, d.normScratch); normErr != nil {
				t.Fatalf("output norm prefix=%d position=%d: %v", prefixLen, position, normErr)
			}
			trunkHiddenStates[position] = append([]float32(nil), d.normScratch...)
		}
		nextToken := qwen38Argmax(trunkLogits)
		if err := qwen38MTPPrimeCache(d, prompt[:prefixLen], trunkHiddenStates); err != nil {
			t.Fatalf("prime MTP prefix=%d: %v", prefixLen, err)
		}
		draftLogits, _, draftErr := qwen38MTPForwardStep(d, nextToken, trunkHiddenStates[prefixLen-1], prefixLen-1, prefixLen == 1, false)
		if draftErr != nil {
			t.Fatalf("MTP draft prefix=%d: %v", prefixLen, draftErr)
		}
		// d.mat reuses the output.weight scratch buffer; preserve MTP logits
		// before the target forward reuses that same scratch allocation.
		draftLogits = append([]float32(nil), draftLogits...)
		targetLogits, _, targetErr := d.ForwardTrace(nextToken, prefixLen)
		if targetErr != nil {
			t.Fatalf("target next forward prefix=%d: %v", prefixLen, targetErr)
		}
		draftTop, targetTop := qwen38Argmax(draftLogits), qwen38Argmax(targetLogits)
		draft10, target10 := qwen35LowbitTop10(draftLogits), qwen35LowbitTop10(targetLogits)
		overlap := 0
		for _, id := range draft10 {
			for _, targetID := range target10 {
				if id == targetID {
					overlap++
				}
			}
		}
		metrics := qwen35LowbitCompare(targetLogits, draftLogits)
		agreement += boolInt(draftTop == targetTop)
		t.Logf("QWEN38_MTP_PROBE target=%q prefix_tokens=%d sampled_token=%d position=%d draft_top1=%d target_top1=%d top1_match=%t top10_overlap=%d/10 cosine=%.8f rmse=%.8g", path, prefixLen, nextToken, prefixLen-1, draftTop, targetTop, draftTop == targetTop, overlap, metrics.Cosine, metrics.RMSE)
	}
	t.Logf("QWEN38_MTP_AGREEMENT samples=%d top1_matches=%d", len(prefixLengths), agreement)
}

func boolInt(value bool) int {
	if value {
		return 1
	}
	return 0
}

// TestQwen38MTPDraftChainAcceptance primes the MTP block's shifted prompt KV
// cache, then checks recursive drafts against the main trunk. It records draft
// and target token latency, but does not batch-verify or commit speculative
// tokens and is not a production speculative-decoding path.
func TestQwen38MTPDraftChainAcceptance(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_MTP_CHAIN_PROBE") != "1" {
		t.Skip("set LOCALAI_QWEN38_MTP_CHAIN_PROBE=1 to probe iterative MTP drafts")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name the exact Qwen3.8 GGUF")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if _, ok := g.Tensors["blk.32.nextn.eh_proj.weight"]; !ok {
		t.Skip("model has no MTP block")
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Modern processors execute programs by repeatedly fetching instructions from memory, decoding their operations, and dispatching work to execution units. The control unit coordinates the pipeline, while arithmetic logic units perform integer operations and floating point units handle numerical calculations. Small caches reduce memory latency, branch prediction avoids pipeline stalls, and out-of-order execution keeps available units busy.", nil)
	if err != nil || len(prompt) < 32 {
		t.Fatalf("MTP chain prompt tokens=%d err=%v", len(prompt), err)
	}
	const draftCount = 4
	maxSeq := len(prompt) + draftCount + 4
	prefixLengths := []int{8, 16, 32, len(prompt)}
	totalAccepted := 0
	totalDrafts := 0
	for _, prefixLen := range prefixLengths {
		probe, err := NewQwen35(g, maxSeq)
		if err != nil {
			t.Fatal(err)
		}
		probe.Reset()
		outputNorm, err := probe.weight("output_norm.weight")
		if err != nil {
			t.Fatal(err)
		}
		trunkHiddenStates := make([][]float32, prefixLen)
		var trunkLogits []float32
		trunkStart := time.Now()
		for position, token := range prompt[:prefixLen] {
			logits, trace, forwardErr := probe.ForwardTrace(token, position)
			if forwardErr != nil {
				t.Fatalf("probe prefix=%d position=%d: %v", prefixLen, position, forwardErr)
			}
			trunkLogits = logits
			if err := probe.normInto(trace[len(trace)-1], outputNorm, probe.normScratch); err != nil {
				t.Fatalf("output norm prefix=%d position=%d: %v", prefixLen, position, err)
			}
			trunkHiddenStates[position] = append([]float32(nil), probe.normScratch...)
		}
		trunkPrefillTime := time.Since(trunkStart)
		firstToken := qwen38Argmax(trunkLogits)
		primeStart := time.Now()
		if err := qwen38MTPPrimeCache(probe, prompt[:prefixLen], trunkHiddenStates); err != nil {
			t.Fatalf("prime MTP prefix=%d: %v", prefixLen, err)
		}
		primeTime := time.Since(primeStart)
		currentToken := firstToken
		currentHidden := trunkHiddenStates[prefixLen-1]
		accepted := 0
		attempted := 0
		for step := 0; step < draftCount; step++ {
			position := prefixLen - 1 + step
			draftStart := time.Now()
			draftLogits, nextHidden, draftErr := qwen38MTPForwardStep(probe, currentToken, currentHidden, position, false, false)
			draftTime := time.Since(draftStart)
			if draftErr != nil {
				t.Fatalf("MTP draft prefix=%d step=%d position=%d: %v", prefixLen, step, position, draftErr)
			}
			draftLogits = append([]float32(nil), draftLogits...)
			draftToken := qwen38Argmax(draftLogits)
			attempted++
			targetStart := time.Now()
			targetLogits, forwardErr := probe.Forward(currentToken, prefixLen+step)
			targetTime := time.Since(targetStart)
			if forwardErr != nil {
				t.Fatalf("verify prefix=%d step=%d: %v", prefixLen, step, forwardErr)
			}
			targetToken := qwen38Argmax(targetLogits)
			metrics := qwen35LowbitCompare(targetLogits, draftLogits)
			draft10, target10 := qwen35LowbitTop10(draftLogits), qwen35LowbitTop10(targetLogits)
			overlap := 0
			for _, id := range draft10 {
				for _, targetID := range target10 {
					if id == targetID {
						overlap++
					}
				}
			}
			t.Logf("QWEN38_MTP_CHAIN_STEP target=%q prefix_tokens=%d step=%d position=%d draft=%d target=%d match=%t top10_overlap=%d/10 cosine=%.8f rmse=%.8g draft_ms=%.3f target_ms=%.3f", path, prefixLen, step, position, draftToken, targetToken, draftToken == targetToken, overlap, metrics.Cosine, metrics.RMSE, float64(draftTime.Microseconds())/1000, float64(targetTime.Microseconds())/1000)
			if draftToken != targetToken {
				break
			}
			accepted++
			currentToken = draftToken
			currentHidden = nextHidden
		}
		totalAccepted += accepted
		totalDrafts += attempted
		t.Logf("QWEN38_MTP_CHAIN target=%q prefix_tokens=%d first_token=%d accepted=%d/%d trunk_prefill_ms=%.1f mtp_cache_prime_ms=%.1f", path, prefixLen, firstToken, accepted, attempted, float64(trunkPrefillTime.Microseconds())/1000, float64(primeTime.Microseconds())/1000)
		probe = nil
		runtime.GC()
	}
	t.Logf("QWEN38_MTP_CHAIN_SUMMARY target=%q total_accepted=%d total_drafts=%d acceptance=%.1f%% aligned_prefix_cache=true absolute_positions=true", path, totalAccepted, totalDrafts, 100*float64(totalAccepted)/float64(totalDrafts))
}

// TestQwen38LowbitNativeV8Q6SustainedTokenGate applies Affine4_64 only to
// every Q6_K matrix in the 32-layer trunk. Q4_K, MTP and output.weight stay v7.
func TestQwen38LowbitNativeV8Q6SustainedTokenGate(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_LOWBIT_V8_Q6_GATE") != "1" {
		t.Skip("set LOCALAI_QWEN38_LOWBIT_V8_Q6_GATE=1 to test all Q6_K trunk matrices")
	}
	if err := lowbitnative.Status(); err != nil {
		t.Fatal(err)
	}
	if nativequant.NativeDLLVersion() != "v7" {
		t.Fatalf("v7 baseline required, selected=%q", nativequant.NativeDLLVersion())
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name the exact Qwen3.8 GGUF")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if arch, _ := g.Metadata["general.architecture"].(string); arch != "qwen35" {
		t.Fatalf("unexpected architecture %q", arch)
	}
	if tensor, ok := g.Tensors["blk.0.attn_qkv.weight"]; ok && tensor.Type == 8 {
		t.Skip("Q8_0 requires a separate raw-activation candidate")
	}
	specs := qwen38LowbitQ6Specs(g)
	if len(specs) < 20 {
		t.Fatalf("found only %d Q6_K trunk matrices", len(specs))
	}
	legacySpecs := make([]qwen35LowbitGateCandidateSpec, len(specs))
	for i, spec := range specs {
		legacySpecs[i] = spec
	}
	packed, shapes := qwen35LowbitPrepareGateCandidates(t, g, legacySpecs)
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("encode Q6 gate prompt: tokens=%d err=%v", len(prompt), err)
	}
	const maxNew = 16
	const decodeForwards = maxNew - 1
	threads := 4
	if raw := os.Getenv("LOCALAI_QWEN38_V8_THREADS"); raw != "" {
		parsed, parseErr := strconv.Atoi(raw)
		if parseErr != nil || parsed < 1 || parsed > 8 {
			t.Fatalf("LOCALAI_QWEN38_V8_THREADS must be 1..8, got %q", raw)
		}
		threads = parsed
	}
	maxSeq := len(prompt) + maxNew + 2
	if maxSeq < 16 {
		maxSeq = 16
	}
	qwen38WarmModel(t, g, tok, prompt, maxSeq)
	baseline, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	baselineTokens := make([]int, 0, maxNew)
	baseline.tokenObserver = func(id int) { baselineTokens = append(baselineTokens, id) }
	baselineStart := time.Now()
	if err := baseline.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("v7 Q6 baseline: %v", err)
	}
	baselineElapsed := time.Since(baselineStart)
	if baseline.LastGenerated() != maxNew || len(baselineTokens) != maxNew {
		t.Fatalf("baseline generated=%d observed=%d", baseline.LastGenerated(), len(baselineTokens))
	}
	baseline = nil
	runtime.GC()
	candidate, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	candidateTokens := make([]int, 0, maxNew)
	candidate.tokenObserver = func(id int) { candidateTokens = append(candidateTokens, id) }
	byName := make(map[string]qwen35LowbitGateCandidateSpec, len(specs))
	counts := make(map[string]int, len(specs))
	for _, spec := range specs {
		byName[spec.name] = spec
	}
	candidate.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		spec, ok := byName[name]
		if !ok {
			return false, nil
		}
		if counts[name] >= decodeForwards {
			return false, fmt.Errorf("Q6 v8 override overflow for %s", name)
		}
		shape := shapes[name]
		if len(x) != shape[1] || len(dst) != shape[0] {
			return false, fmt.Errorf("%s shape x=%d dst=%d want=%dx%d", name, len(x), len(dst), shape[1], shape[0])
		}
		out, callErr := lowbitnative.MatVec(packed[name], shape[0], shape[1], x, false, spec.mode, threads)
		if callErr != nil {
			return false, fmt.Errorf("v8 Q6 MatVec %s: %w", name, callErr)
		}
		copy(dst, out)
		counts[name]++
		return true, nil
	}
	candidateStart := time.Now()
	if err := candidate.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("v8 Q6 candidate: %v", err)
	}
	candidateElapsed := time.Since(candidateStart)
	for _, spec := range specs {
		if counts[spec.name] != decodeForwards {
			t.Errorf("%s overrides=%d want=%d", spec.name, counts[spec.name], decodeForwards)
		}
	}
	matched := equalIntSlices(baselineTokens, candidateTokens)
	speedup := float64(baselineElapsed) / float64(candidateElapsed)
	t.Logf("QWEN38_NATIVE_V8_Q6_GATE target=%q matrices=%d packed_bytes=%d max_new=%d threads=%d baseline_tokens=%v candidate_tokens=%v exact_sequence_match=%t baseline_total=%s candidate_total=%s total_speedup=%.4fx", path, len(specs), lowbitPackedBytes(packed), maxNew, threads, baselineTokens, candidateTokens, matched, baselineElapsed, candidateElapsed, speedup)
	if !matched {
		t.Fatalf("Q6 v8 token sequence differs from v7: baseline=%v candidate=%v", baselineTokens, candidateTokens)
	}
}

// TestQwen38LowbitNativeV8FFNSustainedTokenGate expands the experiment from
// seven sampled projections to every FFN gate/up/down matrix in the 32-layer
// autoregressive trunk. MTP blk.32 and output.weight remain untouched.
func TestQwen38LowbitNativeV8FFNSustainedTokenGate(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_LOWBIT_V8_FFN_GATE") != "1" {
		t.Skip("set LOCALAI_QWEN38_LOWBIT_V8_FFN_GATE=1 to test all Qwen3.8 FFN projections")
	}
	if err := lowbitnative.Status(); err != nil {
		t.Fatal(err)
	}
	if nativequant.NativeDLLVersion() != "v7" {
		t.Fatalf("v7 baseline required, selected=%q", nativequant.NativeDLLVersion())
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name the exact Qwen3.8 GGUF")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if arch, _ := g.Metadata["general.architecture"].(string); arch != "qwen35" {
		t.Fatalf("unexpected Qwen3.8 architecture %q", arch)
	}
	if tensor, ok := g.Tensors["blk.0.attn_qkv.weight"]; ok && tensor.Type == 8 {
		t.Skip("Q8_0 requires a separate raw-activation candidate")
	}
	specs := qwen38LowbitFFNSpecs(g)
	if len(specs) < 80 {
		t.Fatalf("found only %d trunk FFN matrices, expected at least 80", len(specs))
	}
	legacySpecs := make([]qwen35LowbitGateCandidateSpec, len(specs))
	for i, spec := range specs {
		legacySpecs[i] = spec
	}
	packed, shapes := qwen35LowbitPrepareGateCandidates(t, g, legacySpecs)
	for _, spec := range specs {
		if spec.affine3 {
			planar, transcodeErr := lowbit.TranscodeAffine3_32Planar(packed[spec.name])
			if transcodeErr != nil {
				t.Fatalf("transcode %s: %v", spec.name, transcodeErr)
			}
			packed[spec.name] = planar
		}
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("encode FFN gate prompt: tokens=%d err=%v", len(prompt), err)
	}
	const maxNew = 16
	const decodeForwards = maxNew - 1
	threads := 4
	if raw := os.Getenv("LOCALAI_QWEN38_V8_THREADS"); raw != "" {
		parsed, parseErr := strconv.Atoi(raw)
		if parseErr != nil || parsed < 1 || parsed > 8 {
			t.Fatalf("LOCALAI_QWEN38_V8_THREADS must be 1..8, got %q", raw)
		}
		threads = parsed
	}
	maxSeq := len(prompt) + maxNew + 2
	if maxSeq < 16 {
		maxSeq = 16
	}
	qwen38WarmModel(t, g, tok, prompt, maxSeq)

	baseline, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	baselineTokens := make([]int, 0, maxNew)
	baseline.tokenObserver = func(id int) { baselineTokens = append(baselineTokens, id) }
	baselineStart := time.Now()
	if err := baseline.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("v7 FFN baseline: %v", err)
	}
	baselineElapsed := time.Since(baselineStart)
	if baseline.LastGenerated() != maxNew || len(baselineTokens) != maxNew {
		t.Fatalf("baseline generated=%d observed=%d", baseline.LastGenerated(), len(baselineTokens))
	}
	baseline = nil
	runtime.GC()

	candidate, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	candidateTokens := make([]int, 0, maxNew)
	candidate.tokenObserver = func(id int) { candidateTokens = append(candidateTokens, id) }
	byName := make(map[string]qwen35LowbitGateCandidateSpec, len(specs))
	counts := make(map[string]int, len(specs))
	for _, spec := range specs {
		byName[spec.name] = spec
	}
	candidate.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		spec, ok := byName[name]
		if !ok {
			return false, nil
		}
		if counts[name] >= decodeForwards {
			return false, fmt.Errorf("FFN v8 override overflow for %s", name)
		}
		shape := shapes[name]
		if len(x) != shape[1] || len(dst) != shape[0] {
			return false, fmt.Errorf("%s shape x=%d dst=%d want=%dx%d", name, len(x), len(dst), shape[1], shape[0])
		}
		out, callErr := lowbitnative.MatVec(packed[name], shape[0], shape[1], x, spec.affine3, spec.mode, threads)
		if callErr != nil {
			return false, fmt.Errorf("v8 MatVec %s: %w", name, callErr)
		}
		copy(dst, out)
		counts[name]++
		return true, nil
	}
	candidateStart := time.Now()
	if err := candidate.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("v8 FFN candidate: %v", err)
	}
	candidateElapsed := time.Since(candidateStart)
	for _, spec := range specs {
		if counts[spec.name] != decodeForwards {
			t.Errorf("%s overrides=%d want=%d", spec.name, counts[spec.name], decodeForwards)
		}
	}
	matched := equalIntSlices(baselineTokens, candidateTokens)
	speedup := float64(baselineElapsed) / float64(candidateElapsed)
	t.Logf("QWEN38_NATIVE_V8_FFN_GATE target=%q matrices=%d packed_bytes=%d max_new=%d threads=%d baseline_tokens=%v candidate_tokens=%v exact_sequence_match=%t baseline_total=%s candidate_total=%s total_speedup=%.4fx", path, len(specs), lowbitPackedBytes(packed), maxNew, threads, baselineTokens, candidateTokens, matched, baselineElapsed, candidateElapsed, speedup)
	if !matched {
		t.Fatalf("FFN v8 token sequence differs from v7: baseline=%v candidate=%v", baselineTokens, candidateTokens)
	}
}

func lowbitPackedBytes(packed map[string][]byte) uint64 {
	var total uint64
	for _, data := range packed {
		total += uint64(len(data))
	}
	return total
}

// TestQwen38NativeV8Q8SustainedTokenGate evaluates a separate Q8_0 × Q15
// integer-dot path on the installed Q8 model. It leaves Q8 weights untouched.
func TestQwen38NativeV8Q8SustainedTokenGate(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_V8_Q8_TOKEN_GATE") != "1" {
		t.Skip("set LOCALAI_QWEN38_V8_Q8_TOKEN_GATE=1 to test Q8_0 Q15 activation kernels")
	}
	if err := lowbitnative.Status(); err != nil {
		t.Fatal(err)
	}
	if nativequant.NativeDLLVersion() != "v7" {
		t.Fatalf("v7 baseline required, selected=%q", nativequant.NativeDLLVersion())
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name Qwen3.8 Q8_0")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if arch, _ := g.Metadata["general.architecture"].(string); arch != "qwen35" {
		t.Fatalf("unexpected architecture %q", arch)
	}
	names := []string{"blk.0.attn_qkv.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.3.attn_q.weight", "blk.3.attn_v.weight", "blk.15.ffn_gate.weight"}
	rawByName := make(map[string][]byte, len(names))
	shapes := make(map[string][2]int, len(names))
	for _, name := range names {
		tensor, ok := g.Tensors[name]
		if !ok || tensor.Type != 8 || len(tensor.Shape) != 2 {
			t.Fatalf("%s must be Q8_0 matrix, present=%t type=%d shape=%v", name, ok, tensor.Type, tensor.Shape)
		}
		raw, readErr := g.TensorData(name)
		if readErr != nil || len(raw) == 0 {
			t.Fatalf("map %s: bytes=%d err=%v", name, len(raw), readErr)
		}
		rawByName[name] = raw
		shapes[name] = [2]int{int(tensor.Shape[0]), int(tensor.Shape[1])}
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("encode Q8 prompt: tokens=%d err=%v", len(prompt), err)
	}
	const maxNew = 16
	const decodeForwards = maxNew - 1
	threads := 4
	if raw := os.Getenv("LOCALAI_QWEN38_V8_THREADS"); raw != "" {
		parsed, parseErr := strconv.Atoi(raw)
		if parseErr != nil || parsed < 1 || parsed > 8 {
			t.Fatalf("LOCALAI_QWEN38_V8_THREADS must be 1..8, got %q", raw)
		}
		threads = parsed
	}
	maxSeq := len(prompt) + maxNew + 2
	if maxSeq < 16 {
		maxSeq = 16
	}
	qwen38WarmModel(t, g, tok, prompt, maxSeq)
	baseline, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	baselineTokens := make([]int, 0, maxNew)
	baseline.tokenObserver = func(id int) { baselineTokens = append(baselineTokens, id) }
	baselineStart := time.Now()
	if err := baseline.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("v7 Q8 baseline: %v", err)
	}
	baselineElapsed := time.Since(baselineStart)
	if baseline.LastGenerated() != maxNew || len(baselineTokens) != maxNew {
		t.Fatalf("baseline generated=%d observed=%d", baseline.LastGenerated(), len(baselineTokens))
	}
	baseline = nil
	runtime.GC()
	candidate, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	candidateTokens := make([]int, 0, maxNew)
	candidate.tokenObserver = func(id int) { candidateTokens = append(candidateTokens, id) }
	counts := make(map[string]int, len(names))
	candidate.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		raw, ok := rawByName[name]
		if !ok {
			return false, nil
		}
		if counts[name] >= decodeForwards {
			return false, fmt.Errorf("Q8 v8 override overflow for %s", name)
		}
		shape := shapes[name]
		if len(x) != shape[1] || len(dst) != shape[0] {
			return false, fmt.Errorf("%s shape x=%d dst=%d want=%dx%d", name, len(x), len(dst), shape[1], shape[0])
		}
		out, callErr := lowbitnative.MatVecQ8Q15(raw, shape[0], shape[1], x, threads)
		if callErr != nil {
			return false, fmt.Errorf("Q8 v8 MatVec %s: %w", name, callErr)
		}
		copy(dst, out)
		counts[name]++
		return true, nil
	}
	candidateStart := time.Now()
	if err := candidate.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("v8 Q8 candidate: %v", err)
	}
	candidateElapsed := time.Since(candidateStart)
	for _, name := range names {
		if counts[name] != decodeForwards {
			t.Errorf("%s overrides=%d want=%d", name, counts[name], decodeForwards)
		}
	}
	matched := equalIntSlices(baselineTokens, candidateTokens)
	speedup := float64(baselineElapsed) / float64(candidateElapsed)
	t.Logf("QWEN38_NATIVE_V8_Q8_GATE target=%q matrices=%d max_new=%d threads=%d baseline_tokens=%v candidate_tokens=%v exact_sequence_match=%t baseline_total=%s candidate_total=%s total_speedup=%.4fx", path, len(names), maxNew, threads, baselineTokens, candidateTokens, matched, baselineElapsed, candidateElapsed, speedup)
	if !matched {
		t.Fatalf("Q8 v8 token sequence differs from v7: baseline=%v candidate=%v", baselineTokens, candidateTokens)
	}
}

// TestQwen38LowbitOneDecodeGate applies the Q4_K/Q6_K candidates to one
// post-prefill decode forward and requires an exact two-token greedy match.
// The large output head is deliberately excluded: its independent full-vocab
// quality gate is reported by TestQwen38LowbitRealActivationCalibration.
func TestQwen38LowbitOneDecodeGate(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_LOWBIT_ONE_DECODE_GATE") != "1" {
		t.Skip("set LOCALAI_QWEN38_LOWBIT_ONE_DECODE_GATE=1 to run the one-decode Qwen3.8 gate")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name the exact Qwen3.8 GGUF")
	}
	if nativequant.NativeDLLVersion() != "v7" {
		t.Fatalf("one-decode gate requires native v7 baseline, selected DLL=%q", nativequant.NativeDLLVersion())
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if arch, _ := g.Metadata["general.architecture"].(string); arch != "qwen35" {
		t.Fatalf("unexpected Qwen3.8 architecture %q", arch)
	}
	if tensor, ok := g.Tensors["blk.0.attn_qkv.weight"]; ok && tensor.Type == 8 {
		t.Skip("Q8_0 requires a separate raw-activation candidate; this gate targets Q4_K/Q6_K")
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("encode fixed one-decode prompt: tokens=%d err=%v", len(prompt), err)
	}
	const maxNew = 2
	maxSeq := len(prompt) + maxNew + 2
	if maxSeq < 16 {
		maxSeq = 16
	}
	specs := qwen38LowbitGateSpecs()
	if os.Getenv("LOCALAI_QWEN38_V8_ONLY_AFFINE3") == "1" {
		filtered := specs[:0]
		for _, spec := range specs {
			if spec.affine3 {
				filtered = append(filtered, spec)
			}
		}
		specs = filtered
	}
	legacySpecs := make([]qwen35LowbitGateCandidateSpec, len(specs))
	for i, spec := range specs {
		legacySpecs[i] = qwen35LowbitGateCandidateSpec{name: spec.name, kind: spec.kind, affine3: spec.affine3, mode: spec.mode}
	}
	packed, shapes := qwen35LowbitPrepareGateCandidates(t, g, legacySpecs)

	baseline, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	baselineTokens := make([]int, 0, maxNew)
	baseline.tokenObserver = func(id int) { baselineTokens = append(baselineTokens, id) }
	if err := baseline.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("baseline greedy Generate: %v", err)
	}
	if baseline.LastGenerated() != maxNew || len(baselineTokens) != maxNew {
		t.Fatalf("baseline generated=%d observed=%d, want exactly %d", baseline.LastGenerated(), len(baselineTokens), maxNew)
	}
	baseline = nil
	runtime.GC()

	candidate, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	candidateTokens := make([]int, 0, maxNew)
	counts := make(map[string]int, len(specs))
	byName := make(map[string]qwen38LowbitGateSpec, len(specs))
	for _, spec := range specs {
		byName[spec.name] = spec
	}
	armed := false
	candidate.tokenObserver = func(id int) {
		candidateTokens = append(candidateTokens, id)
		armed = len(candidateTokens) == 1
	}
	candidate.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		if !armed {
			return false, nil
		}
		spec, ok := byName[name]
		if !ok {
			return false, nil
		}
		if counts[name] != 0 {
			return false, fmt.Errorf("one-decode gate repeated override for %s", name)
		}
		shape := shapes[name]
		if len(x) != shape[1] || len(dst) != shape[0] {
			return false, fmt.Errorf("%s override shape x=%d dst=%d want=%dx%d", name, len(x), len(dst), shape[1], shape[0])
		}
		var out []float32
		var callErr error
		if spec.affine3 {
			out, callErr = qwen35LowbitMatVecAffine3Parallel(packed[name], shape[0], shape[1], x, spec.mode)
		} else {
			out, callErr = qwen35LowbitMatVecAffine4Parallel(packed[name], shape[0], shape[1], x, spec.mode)
		}
		if callErr != nil {
			return false, fmt.Errorf("candidate MatVec %s: %w", name, callErr)
		}
		if len(out) != len(dst) {
			return false, fmt.Errorf("candidate MatVec %s returned %d values, want %d", name, len(out), len(dst))
		}
		copy(dst, out)
		counts[name]++
		if len(counts) == len(specs) {
			armed = false
		}
		return true, nil
	}
	if err := candidate.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("candidate greedy Generate: %v", err)
	}
	if candidate.LastGenerated() != maxNew || len(candidateTokens) != maxNew {
		t.Fatalf("candidate generated=%d observed=%d, want exactly %d", candidate.LastGenerated(), len(candidateTokens), maxNew)
	}
	for _, spec := range specs {
		if counts[spec.name] != 1 {
			t.Errorf("override count for %s=%d, want exactly one", spec.name, counts[spec.name])
		}
	}
	matched := equalIntSlices(baselineTokens, candidateTokens)
	t.Logf("QWEN38_ONE_DECODE_GATE target=%q baseline_tokens=%v candidate_tokens=%v overrides=%v exact_sequence_match=%t scope=seven_projections_one_decode_forward_output_head_native", path, baselineTokens, candidateTokens, counts, matched)
	if !matched {
		t.Fatalf("Qwen3.8 lowbit one-decode token sequence differs: baseline=%v candidate=%v", baselineTokens, candidateTokens)
	}
}

// TestQwen38LowbitSustainedTokenGate keeps the seven experimental Q4_K/Q6_K
// projections active through multiple decode forwards. Exact token parity is
// required; the output head remains native Q6_K.
func TestQwen38LowbitSustainedTokenGate(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_LOWBIT_SUSTAINED_TOKEN_GATE") != "1" {
		t.Skip("set LOCALAI_QWEN38_LOWBIT_SUSTAINED_TOKEN_GATE=1 to run the sustained Qwen3.8 gate")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name the exact Qwen3.8 GGUF")
	}
	if nativequant.NativeDLLVersion() != "v7" {
		t.Fatalf("sustained gate requires native v7 baseline, selected DLL=%q", nativequant.NativeDLLVersion())
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if arch, _ := g.Metadata["general.architecture"].(string); arch != "qwen35" {
		t.Fatalf("unexpected Qwen3.8 architecture %q", arch)
	}
	if tensor, ok := g.Tensors["blk.0.attn_qkv.weight"]; ok && tensor.Type == 8 {
		t.Skip("Q8_0 requires a separate raw-activation candidate; this gate targets Q4_K/Q6_K")
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("encode fixed sustained-gate prompt: tokens=%d err=%v", len(prompt), err)
	}
	const maxNew = 8
	const decodeForwards = maxNew - 1
	maxSeq := len(prompt) + maxNew + 2
	if maxSeq < 16 {
		maxSeq = 16
	}
	specs := qwen38LowbitGateSpecs()
	if os.Getenv("LOCALAI_QWEN38_V8_ONLY_AFFINE3") == "1" {
		filtered := make([]qwen38LowbitGateSpec, 0, len(specs))
		for _, spec := range specs {
			if spec.affine3 {
				filtered = append(filtered, spec)
			}
		}
		specs = filtered
	}
	legacySpecs := make([]qwen35LowbitGateCandidateSpec, len(specs))
	for i, spec := range specs {
		legacySpecs[i] = qwen35LowbitGateCandidateSpec{name: spec.name, kind: spec.kind, affine3: spec.affine3, mode: spec.mode}
	}
	packed, shapes := qwen35LowbitPrepareGateCandidates(t, g, legacySpecs)

	baseline, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	baselineTokens := make([]int, 0, maxNew)
	baseline.tokenObserver = func(id int) { baselineTokens = append(baselineTokens, id) }
	if err := baseline.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("baseline sustained-gate Generate: %v", err)
	}
	if baseline.LastGenerated() != maxNew || len(baselineTokens) != maxNew {
		t.Fatalf("baseline generated=%d observed=%d, want exactly %d", baseline.LastGenerated(), len(baselineTokens), maxNew)
	}
	baseline = nil
	runtime.GC()

	candidate, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	candidateTokens := make([]int, 0, maxNew)
	candidate.tokenObserver = func(id int) { candidateTokens = append(candidateTokens, id) }
	counts := make(map[string]int, len(specs))
	byName := make(map[string]qwen38LowbitGateSpec, len(specs))
	for _, spec := range specs {
		byName[spec.name] = spec
	}
	candidate.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		spec, ok := byName[name]
		if !ok {
			return false, nil
		}
		if counts[name] >= decodeForwards {
			return false, fmt.Errorf("sustained gate exceeded %d overrides for %s", decodeForwards, name)
		}
		shape := shapes[name]
		if len(x) != shape[1] || len(dst) != shape[0] {
			return false, fmt.Errorf("%s sustained override shape x=%d dst=%d want=%dx%d", name, len(x), len(dst), shape[1], shape[0])
		}
		var out []float32
		var callErr error
		if spec.affine3 {
			out, callErr = qwen35LowbitMatVecAffine3Parallel(packed[name], shape[0], shape[1], x, spec.mode)
		} else {
			out, callErr = qwen35LowbitMatVecAffine4Parallel(packed[name], shape[0], shape[1], x, spec.mode)
		}
		if callErr != nil {
			return false, fmt.Errorf("sustained candidate MatVec %s: %w", name, callErr)
		}
		if len(out) != len(dst) {
			return false, fmt.Errorf("sustained candidate MatVec %s returned %d values, want %d", name, len(out), len(dst))
		}
		copy(dst, out)
		counts[name]++
		return true, nil
	}
	if err := candidate.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("candidate sustained-gate Generate: %v", err)
	}
	if candidate.LastGenerated() != maxNew || len(candidateTokens) != maxNew {
		t.Fatalf("candidate generated=%d observed=%d, want exactly %d", candidate.LastGenerated(), len(candidateTokens), maxNew)
	}
	for _, spec := range specs {
		if counts[spec.name] != decodeForwards {
			t.Errorf("sustained override count for %s=%d, want exactly %d", spec.name, counts[spec.name], decodeForwards)
		}
	}
	matched := equalIntSlices(baselineTokens, candidateTokens)
	t.Logf("QWEN38_SUSTAINED_TOKEN_GATE target=%q max_new=%d baseline_tokens=%v candidate_tokens=%v overrides_per_projection=%d overrides=%v exact_sequence_match=%t scope=seven_projections_all_decode_forwards_output_head_native", path, maxNew, baselineTokens, candidateTokens, decodeForwards, counts, matched)
	if !matched {
		t.Fatalf("Qwen3.8 lowbit sustained token sequence differs: baseline=%v candidate=%v", baselineTokens, candidateTokens)
	}
}

// TestQwen38LowbitNativeV8SustainedTokenGate validates the isolated AVX2 ABI
// v8 implementation against the unchanged v7 model path. It is opt-in and
// never changes the production native DLL loader.
func TestQwen38LowbitNativeV8SustainedTokenGate(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_LOWBIT_V8_TOKEN_GATE") != "1" {
		t.Skip("set LOCALAI_QWEN38_LOWBIT_V8_TOKEN_GATE=1 to run the native-v8 Qwen3.8 gate")
	}
	if err := lowbitnative.Status(); err != nil {
		t.Fatal(err)
	}
	if lowbitnative.ABIVersion() != 8 {
		t.Fatalf("candidate ABI version=%d, want 8", lowbitnative.ABIVersion())
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name the exact Qwen3.8 GGUF")
	}
	if nativequant.NativeDLLVersion() != "v7" {
		t.Fatalf("v7 baseline required, selected native DLL=%q", nativequant.NativeDLLVersion())
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if arch, _ := g.Metadata["general.architecture"].(string); arch != "qwen35" {
		t.Fatalf("unexpected Qwen3.8 architecture %q", arch)
	}
	q8Source := false
	if tensor, ok := g.Tensors["blk.0.attn_qkv.weight"]; ok {
		q8Source = tensor.Type == 8
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("encode native-v8 prompt: tokens=%d err=%v", len(prompt), err)
	}
	const maxNew = 16
	const decodeForwards = maxNew - 1
	candidateThreads := 8
	if raw := os.Getenv("LOCALAI_QWEN38_V8_THREADS"); raw != "" {
		parsed, parseErr := strconv.Atoi(raw)
		if parseErr != nil || parsed < 1 || parsed > 8 {
			t.Fatalf("LOCALAI_QWEN38_V8_THREADS must be 1..8, got %q", raw)
		}
		candidateThreads = parsed
	}
	maxSeq := len(prompt) + maxNew + 2
	if maxSeq < 16 {
		maxSeq = 16
	}
	specs := qwen38LowbitGateSpecs()
	if q8Source {
		specs = qwen38Q8Affine4GateSpecs()
	}
	if os.Getenv("LOCALAI_QWEN38_V8_ONLY_AFFINE3") == "1" {
		filtered := make([]qwen38LowbitGateSpec, 0, len(specs))
		for _, spec := range specs {
			if spec.affine3 {
				filtered = append(filtered, spec)
			}
		}
		specs = filtered
	}
	legacySpecs := make([]qwen35LowbitGateCandidateSpec, len(specs))
	for i, spec := range specs {
		legacySpecs[i] = qwen35LowbitGateCandidateSpec{name: spec.name, kind: spec.kind, affine3: spec.affine3, mode: spec.mode}
	}
	packed, shapes := qwen35LowbitPrepareGateCandidates(t, g, legacySpecs)
	for _, spec := range specs {
		if spec.affine3 {
			planar, transcodeErr := lowbit.TranscodeAffine3_32Planar(packed[spec.name])
			if transcodeErr != nil {
				t.Fatalf("transcode %s for native v8: %v", spec.name, transcodeErr)
			}
			packed[spec.name] = planar
		}
	}
	qwen38WarmModel(t, g, tok, prompt, maxSeq)

	baseline, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	baselineTokens := make([]int, 0, maxNew)
	baseline.tokenObserver = func(id int) { baselineTokens = append(baselineTokens, id) }
	baselineStart := time.Now()
	if err := baseline.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("native-v7 baseline Generate: %v", err)
	}
	baselineElapsed := time.Since(baselineStart)
	if baseline.LastGenerated() != maxNew || len(baselineTokens) != maxNew {
		t.Fatalf("baseline generated=%d observed=%d, want %d", baseline.LastGenerated(), len(baselineTokens), maxNew)
	}
	baseline = nil
	runtime.GC()

	candidate, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	candidateTokens := make([]int, 0, maxNew)
	candidate.tokenObserver = func(id int) { candidateTokens = append(candidateTokens, id) }
	counts := make(map[string]int, len(specs))
	byName := make(map[string]qwen38LowbitGateSpec, len(specs))
	for _, spec := range specs {
		byName[spec.name] = spec
	}
	candidate.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		spec, ok := byName[name]
		if !ok {
			return false, nil
		}
		if counts[name] >= decodeForwards {
			return false, fmt.Errorf("native-v8 gate exceeded %d calls for %s", decodeForwards, name)
		}
		shape := shapes[name]
		if len(x) != shape[1] || len(dst) != shape[0] {
			return false, fmt.Errorf("%s native-v8 override shape x=%d dst=%d want=%dx%d", name, len(x), len(dst), shape[1], shape[0])
		}
		out, callErr := lowbitnative.MatVec(packed[name], shape[0], shape[1], x, spec.affine3, spec.mode, candidateThreads)
		if callErr != nil {
			return false, fmt.Errorf("native-v8 MatVec %s: %w", name, callErr)
		}
		if len(out) != len(dst) {
			return false, fmt.Errorf("native-v8 MatVec %s returned %d values, want %d", name, len(out), len(dst))
		}
		copy(dst, out)
		counts[name]++
		return true, nil
	}
	candidateStart := time.Now()
	if err := candidate.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("native-v8 candidate Generate: %v", err)
	}
	candidateElapsed := time.Since(candidateStart)
	if candidate.LastGenerated() != maxNew || len(candidateTokens) != maxNew {
		t.Fatalf("candidate generated=%d observed=%d, want %d", candidate.LastGenerated(), len(candidateTokens), maxNew)
	}
	for _, spec := range specs {
		if counts[spec.name] != decodeForwards {
			t.Errorf("native-v8 override count for %s=%d, want %d", spec.name, counts[spec.name], decodeForwards)
		}
	}
	matched := equalIntSlices(baselineTokens, candidateTokens)
	totalSpeedup := 0.0
	if candidateElapsed > 0 {
		totalSpeedup = float64(baselineElapsed) / float64(candidateElapsed)
	}
	t.Logf("QWEN38_NATIVE_V8_TOKEN_GATE target=%q max_new=%d threads=%d baseline_tokens=%v candidate_tokens=%v calls_per_projection=%d overrides=%v exact_sequence_match=%t native_baseline=v7 candidate=v8 baseline_total=%s candidate_total=%s total_speedup=%.4fx", path, maxNew, candidateThreads, baselineTokens, candidateTokens, decodeForwards, counts, matched, baselineElapsed, candidateElapsed, totalSpeedup)
	if !matched {
		t.Fatalf("native-v8 Qwen3.8 sequence differs from v7: baseline=%v candidate=%v", baselineTokens, candidateTokens)
	}
}

// TestQwen38LowbitNativeV8OutputHeadGate separately evaluates the complete
// Q6_K output head as Affine4_64. It is restricted to ordinary Qwen3.8 Q4_K_M;
// the abliterated model previously showed a top-1 change and is not eligible.
func TestQwen38LowbitNativeV8OutputHeadGate(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_LOWBIT_V8_OUTPUT_HEAD_GATE") != "1" {
		t.Skip("set LOCALAI_QWEN38_LOWBIT_V8_OUTPUT_HEAD_GATE=1 to evaluate the full output head")
	}
	if err := lowbitnative.Status(); err != nil {
		t.Fatal(err)
	}
	if nativequant.NativeDLLVersion() != "v7" {
		t.Fatalf("output-head baseline requires native v7, selected=%q", nativequant.NativeDLLVersion())
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name Qwen3.8 Q4_K_M")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if tensor := g.Tensors["output.weight"]; tensor.Type != 14 || len(tensor.Shape) != 2 {
		t.Fatalf("output.weight must be Q6_K matrix, got type=%d shape=%v", tensor.Type, tensor.Shape)
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("encode output-head prompt: tokens=%d err=%v", len(prompt), err)
	}
	d, err := NewQwen35(g, len(prompt)+40)
	if err != nil {
		t.Fatal(err)
	}
	captured := make(map[string][][]float32, 1)
	d.projectionObserver = qwen35LowbitProjectionObserver(captured, qwen35LowbitCaptureLimit)
	if err := d.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, 32); err != nil {
		t.Fatalf("capture output-head activations: %v", err)
	}
	vectors := captured["output.weight"]
	if len(vectors) < 24 {
		t.Fatalf("captured only %d output-head vectors", len(vectors))
	}
	packed, err := qwen35LowbitEncodeTensorRows(g, "output.weight", lowbit.EncodeAffine4_64)
	if err != nil {
		t.Fatalf("encode full output head Affine4_64: %v", err)
	}
	defer func() { packed = nil; runtime.GC() }()
	tensor := g.Tensors["output.weight"]
	rows, cols := int(tensor.Shape[0]), int(tensor.Shape[1])
	raw, err := g.TensorData("output.weight")
	if err != nil || len(raw) == 0 {
		t.Fatalf("map native-v7 output head: bytes=%d err=%v", len(raw), err)
	}
	threads := 8
	if value := os.Getenv("LOCALAI_QWEN38_V8_THREADS"); value != "" {
		parsed, parseErr := strconv.Atoi(value)
		if parseErr != nil || parsed < 1 || parsed > 8 {
			t.Fatalf("LOCALAI_QWEN38_V8_THREADS must be 1..8, got %q", value)
		}
		threads = parsed
	}
	evalVectors, evalIndices, err := qwen35LowbitEvenlySpacedVectors(vectors, 4)
	if err != nil {
		t.Fatal(err)
	}
	for i, vector := range evalVectors {
		baseline := make([]float32, rows)
		baselineStart := time.Now()
		used, callErr := nativequant.MatVecInto(raw, vector, baseline, rows, cols, 14, 0)
		baselineElapsed := time.Since(baselineStart)
		if callErr != nil || !used {
			t.Fatalf("native-v7 output-head MatVec vector=%d used=%t err=%v", evalIndices[i], used, callErr)
		}
		candidateStart := time.Now()
		candidate, callErr := lowbitnative.MatVec(packed, rows, cols, vector, false, lowbit.ActivationQ15Group16, threads)
		candidateElapsed := time.Since(candidateStart)
		if callErr != nil {
			t.Fatalf("native-v8 output-head MatVec vector=%d: %v", evalIndices[i], callErr)
		}
		baseTop, candidateTop := qwen35LowbitTop10(baseline), qwen35LowbitTop10(candidate)
		overlap := 0
		for _, id := range baseTop {
			for _, other := range candidateTop {
				if id == other {
					overlap++
				}
			}
		}
		metrics := qwen35LowbitCompare(baseline, candidate)
		speedup := float64(baselineElapsed) / float64(candidateElapsed)
		t.Logf("QWEN38_NATIVE_V8_OUTPUT_HEAD vector_index=%d threads=%d format=Affine4_64 packed_bytes=%d rmse=%.8g cosine=%.9f top1_match=%t top10_overlap=%d/10 native_top1=%d candidate_top1=%d baseline=%s candidate=%s speedup=%.4fx", evalIndices[i], threads, len(packed), metrics.RMSE, metrics.Cosine, baseTop[0] == candidateTop[0], overlap, baseTop[0], candidateTop[0], baselineElapsed, candidateElapsed, speedup)
		if baseTop[0] != candidateTop[0] {
			t.Fatalf("full output-head candidate changed top-1 at activation index %d: native=%d candidate=%d", evalIndices[i], baseTop[0], candidateTop[0])
		}
		baseline, candidate = nil, nil
		runtime.GC()
	}
}
