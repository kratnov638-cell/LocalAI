package model

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
	"time"

	"localai/internal/experimental/lowbit"
	"localai/internal/experimental/q3kref"
	"localai/internal/gguf"
	"localai/internal/nativequant"
	"localai/internal/tokenizer"
)

const qwen35LowbitCaptureLimit = 32

type qwen35LowbitMetrics struct {
	RMSE   float64
	MaxAbs float64
	Cosine float64
}

type qwen35LowbitRowWindow struct {
	StartRow   uint64
	RowCount   uint64
	ByteOffset uint64
	ByteLength uint64
}

// qwen35LowbitOutputHeadWindows describes three bounded, non-overlapping
// output-head row samples. Offsets are relative to the tensor payload for ReadAt.
func qwen35LowbitOutputHeadWindows(rows, rowBytes, windowRows uint64) ([]qwen35LowbitRowWindow, error) {
	if rows == 0 || rowBytes == 0 || windowRows == 0 || windowRows > rows {
		return nil, lowbit.ErrInvalidInput
	}
	starts := [...]uint64{0, (rows - windowRows) / 2, rows - windowRows}
	windows := make([]qwen35LowbitRowWindow, 0, len(starts))
	var previousEnd uint64
	for i, start := range starts {
		if i > 0 && start < previousEnd {
			continue // Small matrices can make the nominal windows overlap.
		}
		if start > math.MaxUint64/rowBytes || windowRows > math.MaxUint64/rowBytes {
			return nil, lowbit.ErrInvalidInput
		}
		offset, length := start*rowBytes, windowRows*rowBytes
		if offset > math.MaxUint64-length || start > rows-windowRows {
			return nil, lowbit.ErrInvalidInput
		}
		windows = append(windows, qwen35LowbitRowWindow{StartRow: start, RowCount: windowRows, ByteOffset: offset, ByteLength: length})
		previousEnd = start + windowRows
	}
	return windows, nil
}

func qwen35LowbitEvenlySpacedVectors(vectors [][]float32, count int) ([][]float32, []int, error) {
	if count < 1 || len(vectors) < count {
		return nil, nil, lowbit.ErrInvalidInput
	}
	selected := make([][]float32, count)
	indices := make([]int, count)
	for i := 0; i < count; i++ {
		index := 0
		if count > 1 {
			index = i * (len(vectors) - 1) / (count - 1)
		}
		if len(vectors[index]) == 0 {
			return nil, nil, lowbit.ErrInvalidInput
		}
		selected[i], indices[i] = vectors[index], index
	}
	return selected, indices, nil
}

// qwen35LowbitProjectionObserver owns every captured vector. Qwen35 reuses
// projection scratch immediately after this callback returns.
func qwen35LowbitProjectionObserver(dst map[string][][]float32, limit int) func(string, []float32) {
	return func(name string, x []float32) {
		if limit <= 0 || len(dst[name]) >= limit {
			return
		}
		dst[name] = append(dst[name], append([]float32(nil), x...))
	}
}

// qwen35LowbitEvaluationVectors bounds expensive reference/candidate MatVec
// comparisons while retaining representative early, middle, and final samples.
// The capture set remains untouched and is still used in full for importance.
func qwen35LowbitEvaluationVectors(vectors [][]float32) ([][]float32, []int) {
	if len(vectors) == 0 {
		return nil, nil
	}
	want := [...]int{0, 4, 8, 12, 16, 20, 24}
	indices := make([]int, 0, 8)
	seen := make(map[int]struct{}, 8)
	for _, index := range want {
		if index >= len(vectors) {
			continue
		}
		if _, exists := seen[index]; exists {
			continue
		}
		seen[index] = struct{}{}
		indices = append(indices, index)
	}
	last := len(vectors) - 1
	if _, exists := seen[last]; !exists {
		indices = append(indices, last)
	}
	eval := make([][]float32, len(indices))
	for i, index := range indices {
		eval[i] = vectors[index]
	}
	return eval, indices
}

func qwen35LowbitCompare(a, b []float32) qwen35LowbitMetrics {
	if len(a) == 0 || len(a) != len(b) {
		return qwen35LowbitMetrics{}
	}
	var squared, aa, bb, ab float64
	maxAbs := 0.0
	for i := range a {
		delta := float64(a[i]) - float64(b[i])
		squared += delta * delta
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
		ab += float64(a[i]) * float64(b[i])
		if v := math.Abs(delta); v > maxAbs {
			maxAbs = v
		}
	}
	cosine := 0.0
	if aa > 0 && bb > 0 {
		cosine = ab / math.Sqrt(aa*bb)
	}
	return qwen35LowbitMetrics{RMSE: math.Sqrt(squared / float64(len(a))), MaxAbs: maxAbs, Cosine: cosine}
}

// qwen35LowbitActivationImportance is mean(x_j^2) over the captured decode
// vectors. It returns one shared per-input-column weighting vector.
func qwen35LowbitActivationImportance(vectors [][]float32) ([]float32, error) {
	if len(vectors) == 0 || len(vectors[0]) == 0 {
		return nil, lowbit.ErrInvalidInput
	}
	importance := make([]float32, len(vectors[0]))
	for _, vector := range vectors {
		if len(vector) != len(importance) {
			return nil, lowbit.ErrInvalidInput
		}
		for j, value := range vector {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return nil, lowbit.ErrInvalidInput
			}
			importance[j] += value * value
		}
	}
	inv := float32(1) / float32(len(vectors))
	for j := range importance {
		importance[j] *= inv
	}
	return importance, nil
}

func qwen35LowbitQuantizedActivation(x []float32, mode lowbit.ActivationMode) ([]int32, []float32, int, error) {
	group, limit := 32, 127
	switch mode {
	case lowbit.ActivationQ8Group32:
	case lowbit.ActivationQ15Group16:
		group, limit = 16, 32767
	default:
		return nil, nil, 0, lowbit.ErrInvalidInput
	}
	if len(x) == 0 || len(x)%group != 0 {
		return nil, nil, 0, lowbit.ErrInvalidInput
	}
	q := make([]int32, len(x))
	scales := make([]float32, len(x)/group)
	for g := range scales {
		start := g * group
		maxAbs := float32(0)
		for _, value := range x[start : start+group] {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return nil, nil, 0, lowbit.ErrInvalidInput
			}
			if a := float32(math.Abs(float64(value))); a > maxAbs {
				maxAbs = a
			}
		}
		scale := float32(1)
		if maxAbs > 1e-20 {
			scale = maxAbs / float32(limit)
		}
		scales[g] = scale
		for i, value := range x[start : start+group] {
			code := int(math.RoundToEven(float64(value / scale)))
			if code < -limit {
				code = -limit
			}
			if code > limit {
				code = limit
			}
			q[start+i] = int32(code)
		}
	}
	return q, scales, group, nil
}

// qwen35LowbitAffineMatVecGrouped is the float64 reference for affine weights.
// It applies the same Q8x32/Q15x16 activation codes and per-group scales as v7,
// then accumulates each floating-weight group in float64.
func qwen35LowbitAffineMatVecGrouped(weights []float32, rows, cols int, x []float32, mode lowbit.ActivationMode) ([]float32, error) {
	if rows <= 0 || cols <= 0 || cols%64 != 0 || len(weights) != rows*cols || len(x) != cols {
		return nil, lowbit.ErrInvalidInput
	}
	qx, scales, group, err := qwen35LowbitQuantizedActivation(x, mode)
	if err != nil {
		return nil, err
	}
	out := make([]float32, rows)
	for row := 0; row < rows; row++ {
		var sum float64
		for start, g := 0, 0; start < cols; start, g = start+group, g+1 {
			var dot float64
			for i := 0; i < group; i++ {
				dot += float64(weights[row*cols+start+i]) * float64(qx[start+i])
			}
			sum += dot * float64(scales[g])
		}
		out[row] = float32(sum)
	}
	return out, nil
}

func qwen35LowbitHalfToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x03ff)
	var bits uint32
	switch exp {
	case 0:
		if mant == 0 {
			bits = sign
		} else {
			e := -14
			for mant&0x0400 == 0 {
				mant <<= 1
				e--
			}
			mant &= 0x03ff
			bits = sign | (uint32(e+127) << 23) | (mant << 13)
		}
	case 31:
		bits = sign | 0x7f800000 | (mant << 13)
	default:
		bits = sign | ((exp + 112) << 23) | (mant << 13)
	}
	return math.Float32frombits(bits)
}

func qwen35Q4KScaleMin(scales []byte, group int) (int, int) {
	if group < 4 {
		return int(scales[group] & 0x3f), int(scales[group+4] & 0x3f)
	}
	return int(scales[group+4]&0x0f) | int(scales[group-4]>>6)<<4,
		int(scales[group+4]>>4) | int(scales[group]>>6)<<4
}

// qwen35Q4KMatVecQuantizedReference evaluates the exact Q4_K integer-dot
// formula with either Q8x32 or Q15x16 activations, using float64 accumulation.
// It is independent of the native SIMD reduction and preserves the Q4_K
// minimum correction against the original (unquantized) activation sums.
func qwen35Q4KMatVecQuantizedReference(raw []byte, rows, cols int, x []float32, mode lowbit.ActivationMode) ([]float32, error) {
	if rows <= 0 || cols <= 0 || cols%256 != 0 || len(x) != cols || len(raw) != rows*(cols/256*144) {
		return nil, lowbit.ErrInvalidInput
	}
	qx, activationScales, groupSize, err := qwen35LowbitQuantizedActivation(x, mode)
	if err != nil || (groupSize != 16 && groupSize != 32) {
		return nil, lowbit.ErrInvalidInput
	}
	rowBytes := cols / 256 * 144
	out := make([]float32, rows)
	for row := 0; row < rows; row++ {
		var dotTotal, minimumTotal float64
		rowRaw := raw[row*rowBytes : (row+1)*rowBytes]
		for block := 0; block < cols/256; block++ {
			p := rowRaw[block*144 : (block+1)*144]
			d := float64(qwen35LowbitHalfToFloat32(binary.LittleEndian.Uint16(p[0:2])))
			dm := float64(qwen35LowbitHalfToFloat32(binary.LittleEndian.Uint16(p[2:4])))
			scaleBytes, quantBytes := p[4:16], p[16:144]
			for g := 0; g < 8; g++ {
				scaleCode, minCode := qwen35Q4KScaleMin(scaleBytes, g)
				weightScale := d * float64(scaleCode)
				weightMin := dm * float64(minCode)
				xbase := block*256 + g*32
				var originalSum float64
				for j := 0; j < 32; j++ {
					originalSum += float64(x[xbase+j])
				}
				minimumTotal += weightMin * originalSum
				for part := 0; part < 32/groupSize; part++ {
					var integerDot int64
					for j := 0; j < groupSize; j++ {
						activationIndex := xbase + part*groupSize + j
						packed := quantBytes[(g/2)*32+part*groupSize+j]
						weightCode := int32(packed & 0x0f)
						if g&1 != 0 {
							weightCode = int32(packed >> 4)
						}
						integerDot += int64(weightCode) * int64(qx[activationIndex])
					}
					activationGroup := (xbase + part*groupSize) / groupSize
					dotTotal += float64(integerDot) * weightScale * float64(activationScales[activationGroup])
				}
			}
		}
		out[row] = float32(dotTotal - minimumTotal)
	}
	return out, nil
}

// TestQwen35LowbitRealActivationCalibration is intentionally opt-in: it loads
// the exact GGUF named by LOCALAI_TEST_QWEN_GGUF and performs a short real decode.
// Do not enable it while another CPU benchmark or inference experiment is active.
func TestQwen35LowbitRealActivationCalibration(t *testing.T) {
	if os.Getenv("LOCALAI_LOWBIT_REAL_ACTIVATIONS") != "1" {
		t.Skip("set LOCALAI_LOWBIT_REAL_ACTIVATIONS=1 to enable real-activation calibration")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Skip("LOCALAI_TEST_QWEN_GGUF must name the exact target GGUF")
	}
	if version := nativequant.NativeDLLVersion(); version != "v7" {
		t.Fatalf("real-activation calibration requires native v7 MatVec baseline; selected DLL=%q", version)
	}

	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if arch, _ := g.Metadata["general.architecture"].(string); arch != "qwen35" && arch != "qwen3.5" {
		t.Fatalf("target %q is not Qwen3.5 (architecture=%q)", path, arch)
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(prompt) == 0 {
		t.Fatal("calibration prompt encoded to no tokens")
	}
	d, err := NewQwen35(g, len(prompt)+40)
	if err != nil {
		t.Fatal(err)
	}

	names := []string{"blk.0.attn_qkv.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"}
	if _, present := g.Tensors["blk.15.ffn_gate.weight"]; present {
		names = append(names, "blk.15.ffn_gate.weight")
	}
	for _, name := range names {
		if _, present := g.Tensors[name]; !present {
			t.Fatalf("required calibration tensor %q is missing", name)
		}
	}
	qkvTensor := g.Tensors["blk.0.attn_qkv.weight"]
	if qkvTensor.Type != 13 || len(qkvTensor.Shape) != 2 || qkvTensor.Shape[0] != 8192 || qkvTensor.Shape[1] != 4096 {
		t.Fatalf("blk.0.attn_qkv.weight must be Q5_K [8192,4096], got type=%d shape=%v", qkvTensor.Type, qkvTensor.Shape)
	}
	downTensor := g.Tensors["blk.0.ffn_down.weight"]
	if downTensor.Type != 14 {
		t.Fatalf("blk.0.ffn_down.weight must be Q6_K for the requested Affine4_64 calibration, got type=%d", downTensor.Type)
	}
	captured := make(map[string][][]float32, len(names))
	d.projectionObserver = qwen35LowbitProjectionObserver(captured, qwen35LowbitCaptureLimit)
	if err := d.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, 32); err != nil {
		t.Fatalf("greedy Qwen3.5 calibration generation: %v", err)
	}
	if d.LastGenerated() < 24 {
		t.Fatalf("calibration generation produced only %d tokens, want at least 24", d.LastGenerated())
	}
	if got := len(captured["blk.0.attn_qkv.weight"]); got != 31 {
		t.Fatalf("captured %d blk.0.attn_qkv.weight activations, want all 31 generated-token vectors", got)
	}
	outputVectors := captured["output.weight"]
	if len(outputVectors) != 31 {
		t.Fatalf("captured %d output.weight activations, want all 31 generated-token vectors", len(outputVectors))
	}
	if os.Getenv("LOCALAI_LOWBIT_FULL_OUTPUT_ONLY") == "1" {
		t.Log("LOCALAI_LOWBIT_FULL_OUTPUT_ONLY=1: skipping per-projection calibration; running full-vocabulary output-head-only evaluation")
		qwen35LowbitFullVocabAffine4(t, g, outputVectors)
		return
	}

	t.Logf("target=%q native_baseline=gguf.File.MatVec(workers=0)/native-v7 generated_tokens=%d captured_per_projection<=%d", path, d.LastGenerated(), qwen35LowbitCaptureLimit)
	for _, name := range names {
		vectors := captured[name]
		if len(vectors) < 24 {
			t.Fatalf("captured only %d decode activations for %s; need at least 24", len(vectors), name)
		}
		evalVectors, evalIndices := qwen35LowbitEvaluationVectors(vectors)
		t.Logf("tensor=%s captured_count=%d evaluated_count=%d evaluated_indices=%v", name, len(vectors), len(evalVectors), evalIndices)
		qwen35LowbitCalibrateProjection(t, g, name, vectors)
	}
	qwen35LowbitCalibrateOutputHead(t, g, outputVectors)
	qwen35LowbitFullVocabAffine4(t, g, outputVectors)
}

type qwen35LowbitGateCandidateSpec struct {
	name    string
	kind    uint32
	affine3 bool
	mode    lowbit.ActivationMode
}

func qwen35LowbitGateCandidateSpecs() []qwen35LowbitGateCandidateSpec {
	return []qwen35LowbitGateCandidateSpec{
		{name: "blk.0.ffn_gate.weight", kind: 12, affine3: true, mode: lowbit.ActivationQ8Group32},
		{name: "blk.0.ffn_up.weight", kind: 12, affine3: true, mode: lowbit.ActivationQ8Group32},
		{name: "blk.0.attn_qkv.weight", kind: 13, mode: lowbit.ActivationQ8Group32},
		{name: "blk.0.ffn_down.weight", kind: 14, mode: lowbit.ActivationQ15Group16},
		{name: "output.weight", kind: 14, mode: lowbit.ActivationQ15Group16},
	}
}

func qwen35LowbitPrepareGateCandidates(t *testing.T, g *gguf.File, specs []qwen35LowbitGateCandidateSpec) (map[string][]byte, map[string][2]int) {
	t.Helper()
	packed := make(map[string][]byte, len(specs))
	shapes := make(map[string][2]int, len(specs))
	for _, spec := range specs {
		tensor, ok := g.Tensors[spec.name]
		if !ok || len(tensor.Shape) != 2 || tensor.Type != spec.kind || tensor.Shape[0] > uint64(int(^uint(0)>>1)) || tensor.Shape[1] > uint64(int(^uint(0)>>1)) {
			qType := map[uint32]string{8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}[spec.kind]
			t.Fatalf("%s must be a %s matrix, got present=%t type=%d shape=%v", spec.name, qType, ok, tensor.Type, tensor.Shape)
		}
		rows, cols := int(tensor.Shape[0]), int(tensor.Shape[1])
		encoder := lowbit.EncodeAffine4_64
		if spec.affine3 {
			encoder = lowbit.EncodeAffine3_32
		}
		encoded, encodeErr := qwen35LowbitEncodeTensorRows(g, spec.name, encoder)
		if encodeErr != nil {
			t.Fatalf("stream and encode %s: %v", spec.name, encodeErr)
		}
		packed[spec.name] = encoded
		shapes[spec.name] = [2]int{rows, cols}
		rate := "4.5bpw Affine4_64"
		if spec.affine3 {
			rate = "4bpw Affine3_32"
		}
		t.Logf("candidate tensor=%s source_type=%d shape=%dx%d format=%s packed_bytes=%d", spec.name, tensor.Type, rows, cols, rate, len(encoded))
	}
	return packed, shapes
}

// TestQwen35LowbitOneDecodeForwardGate perturbs exactly one tokenwise decode
// forward after the first greedy sample. It is opt-in because encoding the
// full output head and running two model generations is expensive.
func TestQwen35LowbitOneDecodeForwardGate(t *testing.T) {
	if os.Getenv("LOCALAI_LOWBIT_ONE_DECODE_GATE") != "1" {
		t.Skip("set LOCALAI_LOWBIT_ONE_DECODE_GATE=1 to run the one-decode-forward gate")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name the exact target GGUF")
	}
	if version := nativequant.NativeDLLVersion(); version != "v7" {
		t.Fatalf("one-decode gate requires native v7 baseline, selected DLL=%q", version)
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("encode fixed gate prompt: tokens=%d err=%v", len(prompt), err)
	}
	const maxNew = 2
	maxSeq := len(prompt) + maxNew + 2
	if maxSeq < 16 {
		maxSeq = 16
	}

	specs := qwen35LowbitGateCandidateSpecs()
	packed, shapes := qwen35LowbitPrepareGateCandidates(t, g, specs)

	baseline, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	baselineTokens := make([]int, 0, maxNew)
	baseline.tokenObserver = func(id int) { baselineTokens = append(baselineTokens, id) }
	if err := baseline.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("baseline greedy Generate: %v", err)
	}
	if len(baselineTokens) != maxNew {
		t.Fatalf("baseline observed %d sampled tokens, want %d", len(baselineTokens), maxNew)
	}
	baseline = nil
	runtime.GC() // Do not retain a second model's recurrent/norm scratch during candidate decode.

	candidate, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	candidateTokens := make([]int, 0, maxNew)
	armed := false
	counts := make(map[string]int, len(specs))
	byName := make(map[string]qwen35LowbitGateCandidateSpec, len(specs))
	for _, spec := range specs {
		byName[spec.name] = spec
	}
	candidate.tokenObserver = func(id int) {
		candidateTokens = append(candidateTokens, id)
		if len(candidateTokens) == 1 {
			armed = true // Only the forward producing token two is perturbed.
		} else {
			armed = false
		}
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
	if len(candidateTokens) != maxNew {
		t.Fatalf("candidate observed %d sampled tokens, want %d", len(candidateTokens), maxNew)
	}
	for _, spec := range specs {
		if counts[spec.name] != 1 {
			t.Errorf("override count for %s = %d, want exactly one", spec.name, counts[spec.name])
		}
	}
	t.Logf("ONE_DECODE_FORWARD_GATE baseline_tokens=%v candidate_tokens=%v baseline_first=%d baseline_second=%d candidate_first=%d candidate_second=%d overrides=%v exact_sequence_match=%t scope=first_decode_forward_only_not_sustained_lowbit", baselineTokens, candidateTokens, baselineTokens[0], baselineTokens[1], candidateTokens[0], candidateTokens[1], counts, equalIntSlices(baselineTokens, candidateTokens))
	if !equalIntSlices(baselineTokens, candidateTokens) {
		t.Fatalf("one-decode candidate token sequence differs: baseline=%v candidate=%v", baselineTokens, candidateTokens)
	}
}

// TestQwen35LowbitSustainedTokenGate keeps the five experimental packed
// projections active for every tokenwise decode forward. It is separately
// opt-in: this is a sustained low-bit perturbation, not the one-forward gate.
func TestQwen35LowbitSustainedTokenGate(t *testing.T) {
	if os.Getenv("LOCALAI_LOWBIT_SUSTAINED_TOKEN_GATE") != "1" {
		t.Skip("set LOCALAI_LOWBIT_SUSTAINED_TOKEN_GATE=1 to run the sustained low-bit token gate")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name the exact target GGUF")
	}
	if version := nativequant.NativeDLLVersion(); version != "v7" {
		t.Fatalf("sustained token gate requires native v7 baseline, selected DLL=%q", version)
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain briefly how a CPU executes instructions.", nil)
	if err != nil || len(prompt) == 0 {
		t.Fatalf("encode fixed sustained-gate prompt: tokens=%d err=%v", len(prompt), err)
	}
	const maxNew = 16
	const decodeForwards = maxNew - 1 // Generate samples token 1 from prefill, then forwards tokens 1..15 to sample 2..16.
	maxSeq := len(prompt) + maxNew + 2
	if maxSeq < 16 {
		maxSeq = 16
	}
	specs := qwen35LowbitGateCandidateSpecs()
	packed, shapes := qwen35LowbitPrepareGateCandidates(t, g, specs)

	baseline, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	baselineTokens := make([]int, 0, maxNew)
	baseline.tokenObserver = func(id int) { baselineTokens = append(baselineTokens, id) }
	baselineStarted := time.Now()
	if err := baseline.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("baseline sustained-gate greedy Generate: %v", err)
	}
	baselineElapsed := time.Since(baselineStarted)
	baselinePrefill := baseline.LastPrefill()
	baselineDecode := baselineElapsed - baselinePrefill
	if baseline.LastGenerated() != maxNew || len(baselineTokens) != maxNew {
		t.Fatalf("baseline generated=%d observed=%d, want exactly %d (a stop token or sequence limit may have ended generation)", baseline.LastGenerated(), len(baselineTokens), maxNew)
	}
	baseline = nil
	runtime.GC() // Keep only one model's recurrent/norm scratch resident during candidate decode.

	candidate, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	candidateTokens := make([]int, 0, maxNew)
	// This observer only records samples. The projection override is active
	// continuously and is deliberately not armed/disarmed by token callbacks.
	candidate.tokenObserver = func(id int) { candidateTokens = append(candidateTokens, id) }
	counts := make(map[string]int, len(specs))
	byName := make(map[string]qwen35LowbitGateCandidateSpec, len(specs))
	for _, spec := range specs {
		byName[spec.name] = spec
	}
	candidate.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		spec, ok := byName[name]
		if !ok {
			return false, nil
		}
		if counts[name] >= decodeForwards {
			return false, fmt.Errorf("sustained token gate exceeded %d overrides for %s", decodeForwards, name)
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
	candidateStarted := time.Now()
	if err := candidate.Generate(context.Background(), prompt, tok, func(string) {}, 0, 1, 1, 0, maxNew); err != nil {
		t.Fatalf("candidate sustained-gate greedy Generate: %v", err)
	}
	candidateElapsed := time.Since(candidateStarted)
	candidatePrefill := candidate.LastPrefill()
	candidateDecode := candidateElapsed - candidatePrefill
	if candidate.LastGenerated() != maxNew || len(candidateTokens) != maxNew {
		t.Fatalf("candidate generated=%d observed=%d, want exactly %d (a stop token or sequence limit may have ended generation)", candidate.LastGenerated(), len(candidateTokens), maxNew)
	}
	for _, spec := range specs {
		if counts[spec.name] != decodeForwards {
			t.Errorf("sustained override count for %s = %d, want exactly %d (one call in each decode forward)", spec.name, counts[spec.name], decodeForwards)
		}
	}
	matched := equalIntSlices(baselineTokens, candidateTokens)
	decodeSpeedup := 0.0
	if candidateDecode > 0 {
		decodeSpeedup = float64(baselineDecode) / float64(candidateDecode)
	}
	totalSpeedup := 0.0
	if candidateElapsed > 0 {
		totalSpeedup = float64(baselineElapsed) / float64(candidateElapsed)
	}
	t.Logf("SUSTAINED_LOWBIT_TOKEN_GATE max_new=%d baseline_tokens=%v candidate_tokens=%v overrides_per_name=%d overrides=%v exact_16_token_sequence_match=%t baseline_elapsed=%s baseline_prefill=%s baseline_decode=%s candidate_elapsed=%s candidate_prefill=%s candidate_decode=%s candidate_decode_speed_vs_native=%.4fx candidate_total_speed_vs_native=%.4fx scope=five_lowbit_projections_active_on_all_%d_decode_forwards_after_prefill_first_sample_unmodified", maxNew, baselineTokens, candidateTokens, decodeForwards, counts, matched, baselineElapsed, baselinePrefill, baselineDecode, candidateElapsed, candidatePrefill, candidateDecode, decodeSpeedup, totalSpeedup, decodeForwards)
	if !matched {
		t.Fatalf("sustained low-bit candidate token sequence differs: baseline=%v candidate=%v", baselineTokens, candidateTokens)
	}
}

func equalIntSlices(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func qwen35LowbitEncodeTensorRows(g *gguf.File, name string, encode func([]float32) ([]byte, error)) ([]byte, error) {
	const chunkRows = uint64(256)
	tensor, ok := g.Tensors[name]
	if !ok || len(tensor.Shape) != 2 || encode == nil {
		return nil, lowbit.ErrInvalidInput
	}
	rows, cols := tensor.Shape[0], tensor.Shape[1]
	blockElements, blockBytes, err := gguf.BlockLayout(tensor.Type)
	if err != nil || cols == 0 || cols%blockElements != 0 || rows > math.MaxUint64/(cols/blockElements*blockBytes) {
		return nil, lowbit.ErrInvalidInput
	}
	rowBytes := cols / blockElements * blockBytes
	if rowBytes == 0 || rows*rowBytes != tensor.Bytes {
		return nil, lowbit.ErrInvalidInput
	}
	packed := make([]byte, 0)
	for first := uint64(0); first < rows; first += chunkRows {
		count := min(chunkRows, rows-first)
		if count > math.MaxUint64/rowBytes || count > uint64(int(^uint(0)>>1))/cols || count*rowBytes > uint64(int(^uint(0)>>1)) {
			return nil, lowbit.ErrInvalidInput
		}
		raw := make([]byte, int(count*rowBytes))
		if err := g.ReadAt(name, first*rowBytes, raw); err != nil {
			return nil, err
		}
		weights, err := gguf.Dequantize(raw, tensor.Type, int(count*cols))
		if err != nil {
			return nil, err
		}
		encoded, err := encode(weights)
		if err != nil {
			return nil, err
		}
		packed = append(packed, encoded...)
	}
	return packed, nil
}

func qwen35LowbitMatVecAffine3Parallel(packed []byte, rows, cols int, x []float32, mode lowbit.ActivationMode) ([]float32, error) {
	return qwen35LowbitMatVecRowsParallel(packed, rows, cols, x, lowbit.Affine3GroupSize, lowbit.Affine3GroupBytes, mode, lowbit.MatVecAffine3_32)
}

func qwen35LowbitMatVecAffine4Parallel(packed []byte, rows, cols int, x []float32, mode lowbit.ActivationMode) ([]float32, error) {
	return qwen35LowbitMatVecRowsParallel(packed, rows, cols, x, lowbit.Affine4GroupSize, lowbit.Affine4GroupBytes, mode, lowbit.MatVecAffine4_64)
}

func qwen35LowbitMatVecRowsParallel(packed []byte, rows, cols int, x []float32, groupSize, groupBytes int, mode lowbit.ActivationMode, matvec func([]byte, int, int, []float32, lowbit.ActivationMode) ([]float32, error)) ([]float32, error) {
	if rows <= 0 || cols <= 0 || groupSize <= 0 || groupBytes <= 0 || cols%groupSize != 0 || len(x) != cols || matvec == nil {
		return nil, lowbit.ErrInvalidInput
	}
	const partitions = 8
	maxInt := int(^uint(0) >> 1)
	groupsPerRow := cols / groupSize
	if rows > maxInt/groupsPerRow/groupBytes {
		return nil, lowbit.ErrInvalidInput
	}
	if len(packed) != rows*groupsPerRow*groupBytes {
		return nil, lowbit.ErrInvalidInput
	}
	out := make([]float32, rows)
	var wg sync.WaitGroup
	errCh := make(chan error, partitions)
	for part := 0; part < partitions; part++ {
		start := rows/partitions*part + min(rows%partitions, part)
		end := rows/partitions*(part+1) + min(rows%partitions, part+1)
		if start == end {
			continue
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			byteStart, byteEnd := start*groupsPerRow*groupBytes, end*groupsPerRow*groupBytes
			partOut, err := matvec(packed[byteStart:byteEnd], end-start, cols, x, mode)
			if err == nil {
				copy(out[start:end], partOut)
			}
			errCh <- err
		}(start, end)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// qwen35LowbitEncodeRows streams the source tensor in bounded row chunks.
// readAt is injected so the row/chunk contract can be tested without a model.
func qwen35LowbitEncodeRows(rows, cols, rowBytes uint64, readAt func(uint64, []byte) error) ([]byte, error) {
	const chunkRows = uint64(1024)
	if rows == 0 || cols == 0 || rowBytes == 0 || cols%64 != 0 || rows > math.MaxUint64/rowBytes {
		return nil, lowbit.ErrInvalidInput
	}
	if cols/64 > math.MaxUint64/lowbit.Affine4GroupBytes {
		return nil, lowbit.ErrInvalidInput
	}
	packedRowBytes := cols / 64 * lowbit.Affine4GroupBytes
	if packedRowBytes == 0 || rows > uint64(int(^uint(0)>>1))/packedRowBytes {
		return nil, lowbit.ErrInvalidInput
	}
	packed := make([]byte, 0, int(rows*packedRowBytes))
	for first := uint64(0); first < rows; first += chunkRows {
		count := min(chunkRows, rows-first)
		if count > math.MaxUint64/rowBytes || first > math.MaxUint64/rowBytes || count*rowBytes > uint64(int(^uint(0)>>1)) {
			return nil, lowbit.ErrInvalidInput
		}
		raw := make([]byte, int(count*rowBytes))
		if err := readAt(first*rowBytes, raw); err != nil {
			return nil, err
		}
		if count > uint64(int(^uint(0)>>1))/cols {
			return nil, lowbit.ErrInvalidInput
		}
		weights, err := gguf.Dequantize(raw, 14, int(count*cols))
		if err != nil {
			return nil, err
		}
		encoded, err := lowbit.EncodeAffine4_64(weights)
		if err != nil {
			return nil, err
		}
		packed = append(packed, encoded...)
	}
	return packed, nil
}

func qwen35LowbitTop10(logits []float32) []int {
	indices := make([]int, 0, 10)
	for i := range logits {
		pos := len(indices)
		for j, old := range indices {
			if logits[i] > logits[old] {
				pos = j
				break
			}
		}
		if pos < 10 {
			indices = append(indices, 0)
			copy(indices[pos+1:], indices[pos:])
			indices[pos] = i
			if len(indices) > 10 {
				indices = indices[:10]
			}
		}
	}
	return indices
}

func qwen35LowbitFullVocabAffine4(t *testing.T, g *gguf.File, vectors [][]float32) {
	t.Helper()
	const name = "output.weight"
	tensor := g.Tensors[name]
	rows, cols := tensor.Shape[0], tensor.Shape[1]
	blockElements, blockBytes, err := gguf.BlockLayout(tensor.Type)
	if err != nil || uint64(cols)%blockElements != 0 {
		t.Fatalf("%s block layout: %d %d %v", name, blockElements, blockBytes, err)
	}
	rowBytes := uint64(cols) / blockElements * blockBytes
	if rowBytes == 0 || rows > math.MaxUint64/rowBytes || rows*rowBytes != tensor.Bytes {
		t.Fatalf("%s row layout mismatch", name)
	}
	packed, err := qwen35LowbitEncodeRows(rows, cols, rowBytes, func(offset uint64, dst []byte) error { return g.ReadAt(name, offset, dst) })
	if err != nil {
		t.Fatalf("stream and encode %s: %v", name, err)
	}
	defer func() { packed = nil; runtime.GC() }()
	for _, index := range []int{0, len(vectors) - 1} {
		vector := vectors[index]
		baseline, err := g.MatVec(name, vector, 0)
		if err != nil {
			t.Fatalf("full-vocabulary native-v7 baseline vector=%d: %v", index, err)
		}
		candidate := make([]float32, int(rows))
		const partitions = 8
		var wg sync.WaitGroup
		errCh := make(chan error, partitions)
		for part := 0; part < partitions; part++ {
			start := int(rows) * part / partitions
			end := int(rows) * (part + 1) / partitions
			wg.Add(1)
			go func(start, end int) {
				defer wg.Done()
				rowGroups := int(cols / 64)
				byteStart, byteEnd := start*rowGroups*lowbit.Affine4GroupBytes, end*rowGroups*lowbit.Affine4GroupBytes
				out, callErr := lowbit.MatVecAffine4_64(packed[byteStart:byteEnd], end-start, int(cols), vector, lowbit.ActivationQ15Group16)
				if callErr == nil {
					copy(candidate[start:end], out)
				}
				errCh <- callErr
			}(start, end)
		}
		wg.Wait()
		close(errCh)
		for callErr := range errCh {
			if callErr != nil {
				t.Fatalf("full-vocabulary Affine4_64 MatVec vector=%d: %v", index, callErr)
			}
		}
		metrics := qwen35LowbitCompare(baseline, candidate)
		baseTop, candTop := qwen35LowbitTop10(baseline), qwen35LowbitTop10(candidate)
		overlap := 0
		for _, id := range baseTop {
			for _, other := range candTop {
				if id == other {
					overlap++
				}
			}
		}
		baseMargin, candMargin := baseline[baseTop[0]]-baseline[baseTop[1]], candidate[candTop[0]]-candidate[candTop[1]]
		t.Logf("FULL_VOCAB_OUTPUT_HEAD_ONLY tensor=%s shape=%dx%d format=Affine4_64 packed_bytes=%d vector_index=%d cosine=%.9f rmse=%.8g max_abs=%.8g top1_match=%t top10_overlap=%d/10 native_top1=%d candidate_top1=%d native_top1_margin=%.8g candidate_top1_margin=%.8g scope=output-head-only_not_full-model", name, rows, cols, len(packed), index, metrics.Cosine, metrics.RMSE, metrics.MaxAbs, baseTop[0] == candTop[0], overlap, baseTop[0], candTop[0], baseMargin, candMargin)
		baseline, candidate = nil, nil
		runtime.GC()
	}
}

// qwen35LowbitCalibrateOutputHead intentionally samples only three 1024-row
// windows. It never calls TensorData or dequantizes the full vocabulary matrix.
func qwen35LowbitCalibrateOutputHead(t *testing.T, g *gguf.File, vectors [][]float32) {
	t.Helper()
	const tensorName = "output.weight"
	tensor, ok := g.Tensors[tensorName]
	if !ok || len(tensor.Shape) != 2 || tensor.Shape[0] != 248320 || tensor.Shape[1] != 4096 || tensor.Type != 14 {
		t.Fatalf("%s must be Q6_K [248320,4096], got type=%d shape=%v", tensorName, tensor.Type, tensor.Shape)
	}
	rows, cols := tensor.Shape[0], tensor.Shape[1]
	if len(vectors) != 31 {
		t.Fatalf("%s activation capture count=%d, want 31", tensorName, len(vectors))
	}
	for i, vector := range vectors {
		if len(vector) != int(cols) {
			t.Fatalf("%s activation %d width=%d want=%d", tensorName, i, len(vector), cols)
		}
	}
	importance, err := qwen35LowbitActivationImportance(vectors)
	if err != nil {
		t.Fatalf("%s activation importance from all captured vectors: %v", tensorName, err)
	}
	evalVectors, evalIndices, err := qwen35LowbitEvenlySpacedVectors(vectors, 4)
	if err != nil {
		t.Fatalf("%s select activation vectors: %v", tensorName, err)
	}
	blockElements, blockBytes, err := gguf.BlockLayout(tensor.Type)
	if err != nil || uint64(cols)%blockElements != 0 {
		t.Fatalf("%s invalid GGUF block layout: elements=%d bytes=%d err=%v", tensorName, blockElements, blockBytes, err)
	}
	rowBytes := uint64(cols) / blockElements * blockBytes
	if rowBytes == 0 || rows > math.MaxUint64/rowBytes || rows*rowBytes != tensor.Bytes {
		t.Fatalf("%s packed payload size mismatch: rows=%d row_bytes=%d tensor_bytes=%d", tensorName, rows, rowBytes, tensor.Bytes)
	}
	windows, err := qwen35LowbitOutputHeadWindows(rows, rowBytes, 1024)
	if err != nil {
		t.Fatalf("%s sample windows: %v", tensorName, err)
	}
	if len(windows) != 3 {
		t.Fatalf("%s produced %d sample windows, want exactly 3", tensorName, len(windows))
	}
	t.Logf("SAMPLED_ROWS_ONLY tensor=%s full_shape=%dx%d full_vocab_evaluation=false windows=%d rows_per_window=1024 row_bytes=%d activation_vectors=%d evaluated_vectors=%v importance_vectors=all_31", tensorName, rows, cols, len(windows), rowBytes, len(vectors), evalIndices)
	mode := lowbit.ActivationQ15Group16 // Native Q6_K v7 activation quantization mode.
	for windowIndex, window := range windows {
		if window.ByteLength > uint64(int(^uint(0)>>1)) {
			t.Fatalf("%s window %d exceeds platform allocation", tensorName, windowIndex)
		}
		if window.ByteOffset > tensor.Bytes || window.ByteLength > tensor.Bytes-window.ByteOffset {
			t.Fatalf("%s window %d exceeds tensor payload bounds", tensorName, windowIndex)
		}
		raw := make([]byte, int(window.ByteLength))
		if err := g.ReadAt(tensorName, window.ByteOffset, raw); err != nil {
			t.Fatalf("%s read sampled rows [%d,%d): %v", tensorName, window.StartRow, window.StartRow+window.RowCount, err)
		}
		elements := int(window.RowCount) * int(cols)
		source, err := gguf.Dequantize(raw, tensor.Type, elements)
		if err != nil {
			t.Fatalf("%s dequantize sampled rows [%d,%d): %v", tensorName, window.StartRow, window.StartRow+window.RowCount, err)
		}
		weightedPacked, err := lowbit.EncodeBlock16AffineWeighted(source, importance)
		if err != nil {
			t.Fatalf("%s encode weighted Block16 sample window %d: %v", tensorName, windowIndex, err)
		}
		affine3Packed, err := lowbit.EncodeAffine3_32(source)
		if err != nil {
			t.Fatalf("%s encode Affine3_32 sample window %d: %v", tensorName, windowIndex, err)
		}
		affine4Packed, err := lowbit.EncodeAffine4_64(source)
		if err != nil {
			t.Fatalf("%s encode Affine4_64 sample window %d: %v", tensorName, windowIndex, err)
		}
		for vectorIndex, vector := range evalVectors {
			baseline := make([]float32, int(window.RowCount))
			used, err := nativequant.MatVecInto(raw, vector, baseline, int(window.RowCount), int(cols), tensor.Type, 0)
			if err != nil || !used {
				t.Fatalf("%s native-v7 Q6_K sampled baseline window=%d vector=%d used=%t err=%v", tensorName, windowIndex, vectorIndex, used, err)
			}
			// The output head directly determines token logits. Compare v7 to
			// an independent scalar FP32 dot over the exact dequantized Q6_K
			// weights and captured model activation, not merely to a candidate
			// kernel that shares v7's activation quantization contract.
			reference := make([]float32, int(window.RowCount))
			for row := range reference {
				var sum float32
				base := row * int(cols)
				for col, value := range vector {
					sum += source[base+col] * value
				}
				reference[row] = sum
			}
			referenceMetrics := qwen35LowbitCompare(reference, baseline)
			t.Logf("OUTPUT_HEAD_V7_VS_FP32 window=%d start_row=%d activation=%d rmse=%.8g max_abs=%.8g cosine=%.9f fp32_argmax=%d v7_argmax=%d", windowIndex, window.StartRow, evalIndices[vectorIndex], referenceMetrics.RMSE, referenceMetrics.MaxAbs, referenceMetrics.Cosine, qwen35LowbitTop10(reference)[0], qwen35LowbitTop10(baseline)[0])
			weighted, err := lowbit.MatVecBlock16Affine(weightedPacked, int(window.RowCount), int(cols), vector, mode)
			if err != nil {
				t.Fatalf("%s weighted Block16 sampled MatVec window=%d vector=%d: %v", tensorName, windowIndex, vectorIndex, err)
			}
			affine3, err := lowbit.MatVecAffine3_32(affine3Packed, int(window.RowCount), int(cols), vector, mode)
			if err != nil {
				t.Fatalf("%s Affine3_32 sampled MatVec window=%d vector=%d: %v", tensorName, windowIndex, vectorIndex, err)
			}
			affine4, err := lowbit.MatVecAffine4_64(affine4Packed, int(window.RowCount), int(cols), vector, mode)
			if err != nil {
				t.Fatalf("%s Affine4_64 sampled MatVec window=%d vector=%d: %v", tensorName, windowIndex, vectorIndex, err)
			}
			wm := qwen35LowbitCompare(baseline, weighted)
			am := qwen35LowbitCompare(baseline, affine3)
			a4m := qwen35LowbitCompare(baseline, affine4)
			t.Logf("SAMPLED_ROWS_ONLY tensor=%s window=%d start_row=%d row_count=%d vector_index=%d weighted_block16_3.5bpw_vs_native_q6k rmse=%.8g max_abs=%.8g cosine=%.9f affine3_32_4bpw_vs_native_q6k rmse=%.8g max_abs=%.8g cosine=%.9f affine4_64_4.5bpw_vs_native_q6k rmse=%.8g max_abs=%.8g cosine=%.9f", tensorName, windowIndex, window.StartRow, window.RowCount, evalIndices[vectorIndex], wm.RMSE, wm.MaxAbs, wm.Cosine, am.RMSE, am.MaxAbs, am.Cosine, a4m.RMSE, a4m.MaxAbs, a4m.Cosine)
		}
		weightedPacked = nil
		affine3Packed = nil
		affine4Packed = nil
		source = nil
		raw = nil
		runtime.GC()
	}
}

func qwen35LowbitCalibrateProjection(t *testing.T, g *gguf.File, name string, vectors [][]float32) {
	t.Helper()
	tensor, ok := g.Tensors[name]
	if !ok || len(tensor.Shape) != 2 || tensor.Shape[0] > uint64(int(^uint(0)>>1)) || tensor.Shape[1] > uint64(int(^uint(0)>>1)) {
		t.Fatalf("%s is not a supported 2-D tensor", name)
	}
	if tensor.Type != 12 && tensor.Type != 13 && tensor.Type != 14 {
		t.Fatalf("%s has type %d; expected Q4_K/Q5_K/Q6_K", name, tensor.Type)
	}
	rows, cols := int(tensor.Shape[0]), int(tensor.Shape[1])
	if rows <= 0 || cols <= 0 || cols%64 != 0 || rows > int(^uint(0)>>1)/cols {
		t.Fatalf("%s has unsupported matrix shape %dx%d (columns must be divisible by 64)", name, rows, cols)
	}
	for i, vector := range vectors {
		if len(vector) != cols {
			t.Fatalf("%s activation %d width=%d want=%d", name, i, len(vector), cols)
		}
	}
	evalVectors, _ := qwen35LowbitEvaluationVectors(vectors)

	raw, err := g.TensorData(name)
	if err != nil {
		t.Fatalf("read source tensor %s: %v", name, err)
	}
	source, err := gguf.Dequantize(raw, tensor.Type, rows*cols)
	raw = nil
	if err != nil {
		t.Fatalf("dequantize source tensor %s: %v", name, err)
	}
	mode := lowbit.ActivationQ8Group32
	if tensor.Type == 14 {
		mode = lowbit.ActivationQ15Group16
	}

	symPacked, err := lowbit.Encode(source)
	if err != nil {
		t.Fatalf("encode symmetric %s: %v", name, err)
	}
	symDecoded, err := lowbit.Decode(symPacked)
	if err != nil {
		t.Fatalf("decode symmetric %s: %v", name, err)
	}
	symmetricWeightMetrics := qwen35LowbitCompare(source, symDecoded)
	t.Logf("tensor=%s source_type=%d shape=%dx%d symmetric_weight rmse=%.8g max_abs=%.8g cosine=%.9f", name, tensor.Type, rows, cols, symmetricWeightMetrics.RMSE, symmetricWeightMetrics.MaxAbs, symmetricWeightMetrics.Cosine)
	symDecoded = nil
	for i, vector := range evalVectors {
		sourceOut, err := g.MatVec(name, vector, 0)
		if err != nil {
			t.Fatalf("native-v7 source MatVec %s vector=%d: %v", name, i, err)
		}
		candidate, err := lowbit.MatVec(symPacked, rows, cols, vector, mode)
		if err != nil {
			t.Fatalf("symmetric candidate MatVec %s vector=%d: %v", name, i, err)
		}
		m := qwen35LowbitCompare(sourceOut, candidate)
		t.Logf("tensor=%s vector=%d symmetric_vs_native_v7 rmse=%.8g max_abs=%.8g cosine=%.9f", name, i, m.RMSE, m.MaxAbs, m.Cosine)
	}
	symPacked = nil
	runtime.GC()

	affinePacked, err := lowbit.EncodeAffine(source)
	if err != nil {
		t.Fatalf("encode affine %s: %v", name, err)
	}
	affineDecoded, err := lowbit.DecodeAffine(affinePacked)
	if err != nil {
		t.Fatalf("decode affine %s: %v", name, err)
	}
	weightMetrics := qwen35LowbitCompare(source, affineDecoded)
	t.Logf("tensor=%s affine_weight rmse=%.8g max_abs=%.8g cosine=%.9f", name, weightMetrics.RMSE, weightMetrics.MaxAbs, weightMetrics.Cosine)
	for i, vector := range evalVectors {
		sourceReference, err := qwen35LowbitAffineMatVecGrouped(source, rows, cols, vector, mode)
		if err != nil {
			t.Fatalf("affine grouped-float64 source reference %s vector=%d: %v", name, i, err)
		}
		candidate, err := qwen35LowbitAffineMatVecGrouped(affineDecoded, rows, cols, vector, mode)
		if err != nil {
			t.Fatalf("affine grouped-float64 candidate %s vector=%d: %v", name, i, err)
		}
		m := qwen35LowbitCompare(sourceReference, candidate)
		t.Logf("tensor=%s vector=%d affine_vs_grouped_float64_source rmse=%.8g max_abs=%.8g cosine=%.9f", name, i, m.RMSE, m.MaxAbs, m.Cosine)
	}
	affinePacked = nil
	affineDecoded = nil
	runtime.GC()

	if cols%lowbit.Block16AffineSize != 0 {
		t.Fatalf("%s input width %d is not divisible by Block16Affine superblock size %d", name, cols, lowbit.Block16AffineSize)
	}
	block16Packed, err := lowbit.EncodeBlock16Affine(source)
	if err != nil {
		t.Fatalf("encode Block16Affine %s: %v", name, err)
	}
	block16Decoded, err := lowbit.DecodeBlock16Affine(block16Packed)
	if err != nil {
		t.Fatalf("decode Block16Affine %s: %v", name, err)
	}
	block16WeightMetrics := qwen35LowbitCompare(source, block16Decoded)
	t.Logf("tensor=%s block16_affine_experimental_weight rmse=%.8g max_abs=%.8g cosine=%.9f", name, block16WeightMetrics.RMSE, block16WeightMetrics.MaxAbs, block16WeightMetrics.Cosine)
	block16Decoded = nil
	for i, vector := range evalVectors {
		sourceOut, err := g.MatVec(name, vector, 0)
		if err != nil {
			t.Fatalf("native-v7 source MatVec %s vector=%d: %v", name, i, err)
		}
		candidate, err := lowbit.MatVecBlock16Affine(block16Packed, rows, cols, vector, mode)
		if err != nil {
			t.Fatalf("Block16Affine MatVec %s vector=%d: %v", name, i, err)
		}
		m := qwen35LowbitCompare(sourceOut, candidate)
		t.Logf("tensor=%s vector=%d block16_affine_experimental_vs_native_v7 rmse=%.8g max_abs=%.8g cosine=%.9f", name, i, m.RMSE, m.MaxAbs, m.Cosine)
	}
	block16Packed = nil
	runtime.GC()

	importance, err := qwen35LowbitActivationImportance(vectors)
	if err != nil {
		t.Fatalf("activation importance %s: %v", name, err)
	}
	weightedPacked, err := lowbit.EncodeBlock16AffineWeighted(source, importance)
	if err != nil {
		t.Fatalf("encode weighted Block16Affine %s: %v", name, err)
	}
	weightedDecoded, err := lowbit.DecodeBlock16Affine(weightedPacked)
	if err != nil {
		t.Fatalf("decode weighted Block16Affine %s: %v", name, err)
	}
	weightedMetrics := qwen35LowbitCompare(source, weightedDecoded)
	t.Logf("tensor=%s block16_affine_weighted_experimental_weight rmse=%.8g max_abs=%.8g cosine=%.9f importance=mean_captured_x_squared", name, weightedMetrics.RMSE, weightedMetrics.MaxAbs, weightedMetrics.Cosine)
	weightedDecoded = nil
	for i, vector := range evalVectors {
		sourceOut, err := g.MatVec(name, vector, 0)
		if err != nil {
			t.Fatalf("native-v7 source MatVec %s vector=%d: %v", name, i, err)
		}
		candidate, err := lowbit.MatVecBlock16Affine(weightedPacked, rows, cols, vector, mode)
		if err != nil {
			t.Fatalf("weighted Block16Affine MatVec %s vector=%d: %v", name, i, err)
		}
		m := qwen35LowbitCompare(sourceOut, candidate)
		t.Logf("tensor=%s vector=%d block16_affine_weighted_experimental_vs_native_v7 rmse=%.8g max_abs=%.8g cosine=%.9f", name, i, m.RMSE, m.MaxAbs, m.Cosine)
	}
	weightedPacked = nil
	runtime.GC()

	affine3Packed, err := lowbit.EncodeAffine3_32(source)
	if err != nil {
		t.Fatalf("encode Affine3_32 %s: %v", name, err)
	}
	affine3Decoded, err := lowbit.DecodeAffine3_32(affine3Packed)
	if err != nil {
		t.Fatalf("decode Affine3_32 %s: %v", name, err)
	}
	affine3WeightMetrics := qwen35LowbitCompare(source, affine3Decoded)
	t.Logf("tensor=%s affine3_32_experimental_weight rmse=%.8g max_abs=%.8g cosine=%.9f", name, affine3WeightMetrics.RMSE, affine3WeightMetrics.MaxAbs, affine3WeightMetrics.Cosine)
	affine3Decoded = nil
	for i, vector := range evalVectors {
		sourceOut, err := g.MatVec(name, vector, 0)
		if err != nil {
			t.Fatalf("native-v7 source MatVec %s vector=%d: %v", name, i, err)
		}
		candidate, err := lowbit.MatVecAffine3_32(affine3Packed, rows, cols, vector, mode)
		if err != nil {
			t.Fatalf("Affine3_32 MatVec %s vector=%d: %v", name, i, err)
		}
		m := qwen35LowbitCompare(sourceOut, candidate)
		t.Logf("tensor=%s vector=%d affine3_32_experimental_vs_native_v7 rmse=%.8g max_abs=%.8g cosine=%.9f", name, i, m.RMSE, m.MaxAbs, m.Cosine)
	}
	affine3Packed = nil
	runtime.GC()

	// The higher-rate candidate is limited to the requested Q5_K/Q6_K
	// projections; Q4_K tensors do not need this additional calibration.
	if tensor.Type == 13 || tensor.Type == 14 {
		affine4Packed, err := lowbit.EncodeAffine4_64(source)
		if err != nil {
			t.Fatalf("encode Affine4_64 %s: %v", name, err)
		}
		affine4Decoded, err := lowbit.DecodeAffine4_64(affine4Packed)
		if err != nil {
			t.Fatalf("decode Affine4_64 %s: %v", name, err)
		}
		affine4WeightMetrics := qwen35LowbitCompare(source, affine4Decoded)
		t.Logf("tensor=%s affine4_64_4.5bpw_experimental_weight rmse=%.8g max_abs=%.8g cosine=%.9f", name, affine4WeightMetrics.RMSE, affine4WeightMetrics.MaxAbs, affine4WeightMetrics.Cosine)
		affine4Decoded = nil
		for i, vector := range evalVectors {
			sourceOut, err := g.MatVec(name, vector, 0)
			if err != nil {
				t.Fatalf("native-v7 source MatVec %s vector=%d: %v", name, i, err)
			}
			candidate, err := lowbit.MatVecAffine4_64(affine4Packed, rows, cols, vector, mode)
			if err != nil {
				t.Fatalf("Affine4_64 MatVec %s vector=%d: %v", name, i, err)
			}
			m := qwen35LowbitCompare(sourceOut, candidate)
			t.Logf("tensor=%s vector=%d affine4_64_4.5bpw_experimental_vs_native_v7 rmse=%.8g max_abs=%.8g cosine=%.9f", name, i, m.RMSE, m.MaxAbs, m.Cosine)
		}
		affine4Packed = nil
		runtime.GC()
	}

	q3kPacked, err := q3kref.Encode(source)
	if err != nil {
		t.Fatalf("encode q3kref encoder_not_upstream_optimizer %s: %v", name, err)
	}
	q3kDecoded, err := q3kref.Decode(q3kPacked)
	if err != nil {
		t.Fatalf("decode q3kref encoder_not_upstream_optimizer %s: %v", name, err)
	}
	q3kWeightMetrics := qwen35LowbitCompare(source, q3kDecoded)
	t.Logf("tensor=%s q3kref_encoder_not_upstream_optimizer_weight rmse=%.8g max_abs=%.8g cosine=%.9f", name, q3kWeightMetrics.RMSE, q3kWeightMetrics.MaxAbs, q3kWeightMetrics.Cosine)
	for i, vector := range evalVectors {
		sourceReference, err := qwen35LowbitAffineMatVecGrouped(source, rows, cols, vector, mode)
		if err != nil {
			t.Fatalf("q3kref grouped-float64 source reference %s vector=%d: %v", name, i, err)
		}
		candidate, err := qwen35LowbitAffineMatVecGrouped(q3kDecoded, rows, cols, vector, mode)
		if err != nil {
			t.Fatalf("q3kref grouped-float64 candidate %s vector=%d: %v", name, i, err)
		}
		m := qwen35LowbitCompare(sourceReference, candidate)
		t.Logf("tensor=%s vector=%d q3kref_encoder_not_upstream_optimizer_vs_grouped_float64_source rmse=%.8g max_abs=%.8g cosine=%.9f", name, i, m.RMSE, m.MaxAbs, m.Cosine)
	}
	q3kPacked = nil
	q3kDecoded = nil
	source = nil
	runtime.GC()
}

func TestQwen35LowbitHelperActivationImportance(t *testing.T) {
	vectors := [][]float32{{1, 2, 3}, {3, 4, 5}}
	got, err := qwen35LowbitActivationImportance(vectors)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{5, 10, 17}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("importance[%d]=%g want=%g", i, got[i], want[i])
		}
	}
	if _, err := qwen35LowbitActivationImportance(nil); err == nil {
		t.Fatal("accepted empty activation capture")
	}
	if _, err := qwen35LowbitActivationImportance([][]float32{{1}, {1, 2}}); err == nil {
		t.Fatal("accepted inconsistent activation widths")
	}
	if _, err := qwen35LowbitActivationImportance([][]float32{{float32(math.NaN())}}); err == nil {
		t.Fatal("accepted non-finite activation")
	}
}

func TestQwen35LowbitHelperObserverCopiesScratch(t *testing.T) {
	captured := map[string][][]float32{}
	observe := qwen35LowbitProjectionObserver(captured, 2)
	scratch := []float32{1, 2, 3}
	observe("blk.0.ffn_gate.weight", scratch)
	scratch[0] = 99
	observe("blk.0.ffn_gate.weight", scratch)
	scratch[1] = 88
	observe("blk.0.ffn_gate.weight", scratch) // capture limit is enforced
	got := captured["blk.0.ffn_gate.weight"]
	if len(got) != 2 || got[0][0] != 1 || got[1][0] != 99 || got[0][1] != 2 {
		t.Fatalf("observer did not preserve independent activation copies: %#v", got)
	}
}

func TestQwen35LowbitHelperEvaluationVectorSelection(t *testing.T) {
	vectors := make([][]float32, 32)
	for i := range vectors {
		vectors[i] = []float32{float32(i)}
	}
	eval, indices := qwen35LowbitEvaluationVectors(vectors)
	want := []int{0, 4, 8, 12, 16, 20, 24, 31}
	if len(eval) != len(want) || len(indices) != len(want) {
		t.Fatalf("selected %d vectors / %d indices, want %d", len(eval), len(indices), len(want))
	}
	for i, index := range want {
		if indices[i] != index || eval[i][0] != float32(index) {
			t.Fatalf("selection[%d]=index %d vector %v, want index %d", i, indices[i], eval[i], index)
		}
	}
	short, shortIndices := qwen35LowbitEvaluationVectors(vectors[:5])
	if len(short) != 2 || len(shortIndices) != 2 || shortIndices[0] != 0 || shortIndices[1] != 4 {
		t.Fatalf("short selection should contain unique valid indices, got %v", shortIndices)
	}
	if empty, emptyIndices := qwen35LowbitEvaluationVectors(nil); len(empty) != 0 || len(emptyIndices) != 0 {
		t.Fatalf("empty selection should be empty, got %v", emptyIndices)
	}
}

func TestQwen35LowbitOutputHeadWindowOffsetsAndBounds(t *testing.T) {
	windows, err := qwen35LowbitOutputHeadWindows(4096, 3360, 1024)
	if err != nil {
		t.Fatal(err)
	}
	wantStarts := []uint64{0, 1536, 3072}
	if len(windows) != len(wantStarts) {
		t.Fatalf("got %d windows, want %d", len(windows), len(wantStarts))
	}
	for i, window := range windows {
		wantOffset := wantStarts[i] * 3360
		if window.StartRow != wantStarts[i] || window.RowCount != 1024 || window.ByteOffset != wantOffset || window.ByteLength != 1024*3360 {
			t.Fatalf("window %d=%+v, want start=%d offset=%d length=%d", i, window, wantStarts[i], wantOffset, 1024*3360)
		}
		if window.ByteOffset+window.ByteLength > 4096*3360 {
			t.Fatalf("window %d exceeds tensor payload", i)
		}
	}
	for _, tc := range []struct {
		rows, rowBytes, windowRows uint64
	}{
		{0, 3360, 1024},
		{4096, 0, 1024},
		{4096, 3360, 0},
		{1023, 3360, 1024},
		{math.MaxUint64, 2, 1},
	} {
		if _, err := qwen35LowbitOutputHeadWindows(tc.rows, tc.rowBytes, tc.windowRows); err == nil {
			t.Fatalf("accepted invalid window bounds rows=%d rowBytes=%d windowRows=%d", tc.rows, tc.rowBytes, tc.windowRows)
		}
	}
}

func TestQwen35LowbitOutputHeadWindowsReadExactGGUFPayloadRows(t *testing.T) {
	const rows, cols, rowBytes = uint64(6), uint64(256), uint64(210) // Q6_K: 256 elements / 210 bytes.
	var file bytes.Buffer
	file.WriteString("GGUF")
	_ = binary.Write(&file, binary.LittleEndian, uint32(3)) // GGUF v3
	_ = binary.Write(&file, binary.LittleEndian, uint64(1)) // tensor count
	_ = binary.Write(&file, binary.LittleEndian, uint64(0)) // metadata count
	_ = binary.Write(&file, binary.LittleEndian, uint64(len("output.weight")))
	file.WriteString("output.weight")
	_ = binary.Write(&file, binary.LittleEndian, uint32(2)) // dimensions
	_ = binary.Write(&file, binary.LittleEndian, cols)      // GGUF dimension order is reversed by Open
	_ = binary.Write(&file, binary.LittleEndian, rows)
	_ = binary.Write(&file, binary.LittleEndian, uint32(14)) // Q6_K
	_ = binary.Write(&file, binary.LittleEndian, uint64(0))  // payload-relative offset
	for file.Len()%32 != 0 {
		file.WriteByte(0)
	}
	dataStart := file.Len()
	payload := make([]byte, int(rows*rowBytes))
	for row := uint64(0); row < rows; row++ {
		for i := uint64(0); i < rowBytes; i++ {
			payload[row*rowBytes+i] = byte(0x20 + row)
		}
	}
	file.Write(payload)
	path := filepath.Join(t.TempDir(), "output-head-windows.gguf")
	if err := os.WriteFile(path, file.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	tensor, ok := g.Tensors["output.weight"]
	if !ok || tensor.Shape[0] != rows || tensor.Shape[1] != cols || tensor.Type != 14 || tensor.Offset != uint64(dataStart) || tensor.Bytes != uint64(len(payload)) {
		t.Fatalf("synthetic output.weight metadata mismatch: %+v data_start=%d", tensor, dataStart)
	}

	windows, err := qwen35LowbitOutputHeadWindows(rows, rowBytes, 2)
	if err != nil {
		t.Fatal(err)
	}
	wantStarts := []uint64{0, 2, 4}
	for i, window := range windows {
		if i >= len(wantStarts) {
			t.Fatalf("unexpected extra window %d: %+v", i, window)
		}
		if window.StartRow != wantStarts[i] || window.ByteOffset != wantStarts[i]*rowBytes || window.ByteLength != 2*rowBytes {
			t.Fatalf("window %d=%+v, want start=%d offset=%d length=%d", i, window, wantStarts[i], wantStarts[i]*rowBytes, 2*rowBytes)
		}
		got := make([]byte, int(window.ByteLength))
		if err := g.ReadAt("output.weight", window.ByteOffset, got); err != nil {
			t.Fatalf("ReadAt window %d: %v", i, err)
		}
		start := int(window.StartRow * rowBytes)
		want := payload[start : start+len(got)]
		if !bytes.Equal(got, want) {
			t.Fatalf("window %d rows [%d,%d) returned payload from wrong rows", i, window.StartRow, window.StartRow+window.RowCount)
		}
		for row := 0; row < 2; row++ {
			marker := byte(0x20 + window.StartRow + uint64(row))
			if got[row*int(rowBytes)] != marker || got[(row+1)*int(rowBytes)-1] != marker {
				t.Fatalf("window %d local row %d marker mismatch: first=%02x last=%02x want=%02x", i, row, got[row*int(rowBytes)], got[(row+1)*int(rowBytes)-1], marker)
			}
		}
	}
	if len(windows) != len(wantStarts) {
		t.Fatalf("got %d windows, want %d", len(windows), len(wantStarts))
	}
}

func TestQwen35LowbitEvenlySpacedOutputActivations(t *testing.T) {
	vectors := make([][]float32, 31)
	for i := range vectors {
		vectors[i] = []float32{float32(i)}
	}
	selected, indices, err := qwen35LowbitEvenlySpacedVectors(vectors, 4)
	if err != nil {
		t.Fatal(err)
	}
	want := []int{0, 10, 20, 30}
	for i := range want {
		if indices[i] != want[i] || selected[i][0] != float32(want[i]) {
			t.Fatalf("selected[%d]=index %d value %v, want index %d", i, indices[i], selected[i], want[i])
		}
	}
	if _, _, err := qwen35LowbitEvenlySpacedVectors(vectors[:3], 4); err == nil {
		t.Fatal("accepted fewer activations than requested")
	}
}

func TestQwen35LowbitHelperAffineGroupedReference(t *testing.T) {
	weights := make([]float32, 2*64)
	for i := range weights {
		weights[i] = float32(math.Sin(float64(i)*0.13) * 0.7)
	}
	x := make([]float32, 64)
	for i := range x {
		x[i] = float32(math.Cos(float64(i)*0.17) * 1.2)
	}
	for _, mode := range []lowbit.ActivationMode{lowbit.ActivationQ8Group32, lowbit.ActivationQ15Group16} {
		got, err := qwen35LowbitAffineMatVecGrouped(weights, 2, 64, x, mode)
		if err != nil {
			t.Fatal(err)
		}
		qx, scales, group, err := qwen35LowbitQuantizedActivation(x, mode)
		if err != nil {
			t.Fatal(err)
		}
		for row := 0; row < 2; row++ {
			var want64 float64
			for start, g := 0, 0; start < 64; start, g = start+group, g+1 {
				var dot float64
				for j := 0; j < group; j++ {
					dot += float64(weights[row*64+start+j]) * float64(qx[start+j])
				}
				want64 += dot * float64(scales[g])
			}
			if math.Abs(float64(got[row])-want64) > 1e-5 {
				t.Fatalf("mode=%d row=%d got=%g want=%g", mode, row, got[row], want64)
			}
		}
	}
}

func TestQwen35LowbitHelperMetrics(t *testing.T) {
	identical := []float32{1, -2, 3}
	m := qwen35LowbitCompare(identical, append([]float32(nil), identical...))
	if m.RMSE != 0 || m.MaxAbs != 0 || math.Abs(m.Cosine-1) > 1e-12 {
		t.Fatalf("identical-vector metrics are incorrect: %+v", m)
	}
	wide := qwen35LowbitCompare([]float32{100000000}, []float32{1})
	if wide.MaxAbs != 99999999 || wide.RMSE != 99999999 {
		t.Fatalf("metric subtraction lost precision before widening: %+v", wide)
	}
}

func TestQwen35LowbitEncodeRowsUsesBoundedSequentialChunks(t *testing.T) {
	const rows, cols, rowBytes = uint64(1025), uint64(256), uint64(210)
	var calls int
	var offsets []uint64
	var lengths []int
	packed, err := qwen35LowbitEncodeRows(rows, cols, rowBytes, func(offset uint64, dst []byte) error {
		calls++
		offsets = append(offsets, offset)
		lengths = append(lengths, len(dst))
		return nil // Zero-filled Q6_K blocks dequantize to zero weights.
	})
	if err != nil {
		t.Fatal(err)
	}
	wantBytes := int(rows * (cols / 64) * lowbit.Affine4GroupBytes)
	if len(packed) != wantBytes {
		t.Fatalf("packed bytes=%d want=%d", len(packed), wantBytes)
	}
	if calls != 2 || offsets[0] != 0 || offsets[1] != 1024*rowBytes || lengths[0] != 1024*int(rowBytes) || lengths[1] != int(rowBytes) {
		t.Fatalf("unexpected read chunks: calls=%d offsets=%v lengths=%v", calls, offsets, lengths)
	}
}
