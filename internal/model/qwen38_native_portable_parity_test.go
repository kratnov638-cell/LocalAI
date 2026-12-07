package model

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"localai/internal/experimental/lowbitnative"
	"localai/internal/gguf"
	"localai/internal/nativequant"
	"localai/internal/tokenizer"
)

// portableQwenMatVec reproduces File.MatVecInto's portable fallback: decode
// each packed weight row to FP32, then accumulate weight*x in scalar FP32 order.
// It deliberately bypasses nativequant so this can be compared with v7 in one
// process, using identical activations and model state.
func portableQwenMatVec(g *gguf.File, name string, x, dst []float32) error {
	t, ok := g.Tensors[name]
	if !ok || len(t.Shape) != 2 {
		return fmt.Errorf("%s: expected a 2-D tensor", name)
	}
	rows, cols := int(t.Shape[0]), int(t.Shape[1])
	if rows < 1 || cols != len(x) || len(dst) != rows || t.Bytes%uint64(rows) != 0 {
		return fmt.Errorf("%s: invalid shape or row byte size", name)
	}
	raw, err := g.TensorData(name)
	if err != nil {
		return err
	}
	rowBytes := int(t.Bytes / uint64(rows))
	if len(raw) != rows*rowBytes {
		return fmt.Errorf("%s: mapped tensor size %d != %d rows * %d bytes", name, len(raw), rows, rowBytes)
	}
	workers := min(runtime.GOMAXPROCS(0), rows)
	if workers < 1 {
		workers = 1
	}
	var next int64
	var firstErr error
	var errOnce sync.Once
	var wg sync.WaitGroup
	wg.Add(workers)
	for worker := 0; worker < workers; worker++ {
		go func() {
			defer wg.Done()
			weights := make([]float32, cols)
			for row := int(atomic.AddInt64(&next, 1) - 1); row < rows; row = int(atomic.AddInt64(&next, 1) - 1) {
				packed := raw[row*rowBytes : (row+1)*rowBytes]
				if err := gguf.DequantizeInto(packed, t.Type, weights); err != nil {
					errOnce.Do(func() { firstErr = fmt.Errorf("%s row %d: %w", name, row, err) })
					return
				}
				var sum float32
				for col, value := range x {
					sum += weights[col] * value
				}
				dst[row] = sum
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}
	return nil
}

func float64QwenMatVec(g *gguf.File, name string, x, dst []float32) error {
	t, ok := g.Tensors[name]
	if !ok || len(t.Shape) != 2 {
		return fmt.Errorf("%s: expected a 2-D tensor", name)
	}
	rows, cols := int(t.Shape[0]), int(t.Shape[1])
	if rows < 1 || cols != len(x) || len(dst) != rows || t.Bytes%uint64(rows) != 0 {
		return fmt.Errorf("%s: invalid shape or row byte size", name)
	}
	raw, err := g.TensorData(name)
	if err != nil {
		return err
	}
	rowBytes := int(t.Bytes / uint64(rows))
	if len(raw) != rows*rowBytes {
		return fmt.Errorf("%s: mapped tensor size %d != %d rows * %d bytes", name, len(raw), rows, rowBytes)
	}
	weights := make([]float32, cols)
	for row := 0; row < rows; row++ {
		if err := gguf.DequantizeInto(raw[row*rowBytes:(row+1)*rowBytes], t.Type, weights); err != nil {
			return fmt.Errorf("%s row %d: %w", name, row, err)
		}
		var sum float64
		for col, value := range x {
			sum += float64(weights[col]) * float64(value)
		}
		dst[row] = float32(sum)
	}
	return nil
}

func qwenLogitParity(got, want []float32) (maxAbs, rmse, cosine float64, gotTop1, wantTop1 int) {
	gotTop1, wantTop1 = 0, 0
	var sumSq, dot, gotNorm, wantNorm float64
	for i := range got {
		delta := float64(got[i] - want[i])
		if math.Abs(delta) > maxAbs {
			maxAbs = math.Abs(delta)
		}
		sumSq += delta * delta
		dot += float64(got[i]) * float64(want[i])
		gotNorm += float64(got[i]) * float64(got[i])
		wantNorm += float64(want[i]) * float64(want[i])
		if got[i] > got[gotTop1] {
			gotTop1 = i
		}
		if want[i] > want[wantTop1] {
			wantTop1 = i
		}
	}
	if len(got) > 0 {
		rmse = math.Sqrt(sumSq / float64(len(got)))
	}
	if gotNorm > 0 && wantNorm > 0 {
		cosine = dot / math.Sqrt(gotNorm*wantNorm)
	}
	return
}

func qwenStateMaxAbs(a, b map[int][]float32) float64 {
	var maxAbs float64
	for layer, av := range a {
		bv := b[layer]
		if len(av) != len(bv) {
			return math.Inf(1)
		}
		for i := range av {
			if delta := math.Abs(float64(av[i] - bv[i])); delta > maxAbs {
				maxAbs = delta
			}
		}
	}
	return maxAbs
}

func qwenGreedyToken(logits []float32) int {
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	return best
}

// Set LOCALAI_QWEN38_NATIVE_PORTABLE_PARITY=1 and LOCALAI_TEST_QWEN_GGUF to a
// real Qwen3.8 GGUF. This isolates the numerical effect of v7 MatVec from the
// exact same model running the portable dequantize+FP32-dot implementation.
func TestQwen38NativeAgainstPortableMatVec(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_NATIVE_PORTABLE_PARITY") != "1" {
		t.Skip("set LOCALAI_QWEN38_NATIVE_PORTABLE_PARITY=1 to compare v7 with portable MatVec")
	}
	version := nativequant.NativeDLLVersion()
	if version == "unavailable" {
		t.Fatalf("this parity gate requires a native quant DLL, got %q", version)
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF is required")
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
	ids, err := tok.Encode("Explain how a computer processor executes instructions, using clear steps and a short example.", nil)
	if err != nil {
		t.Fatal(err)
	}
	steps := 2
	if raw := os.Getenv("LOCALAI_QWEN38_NATIVE_PORTABLE_STEPS"); raw != "" {
		steps, err = strconv.Atoi(raw)
		if err != nil || steps < 1 {
			t.Fatalf("invalid LOCALAI_QWEN38_NATIVE_PORTABLE_STEPS %q", raw)
		}
	}
	steps = min(steps, len(ids))
	genSteps := 8
	if raw := os.Getenv("LOCALAI_QWEN38_NATIVE_PORTABLE_GENERATE_STEPS"); raw != "" {
		genSteps, err = strconv.Atoi(raw)
		if err != nil || genSteps < 0 {
			t.Fatalf("invalid LOCALAI_QWEN38_NATIVE_PORTABLE_GENERATE_STEPS %q", raw)
		}
	}
	maxSeq := max(16, steps+genSteps+1)
	native, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	portable, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	// Select the same named projection across DLL variants. Map iteration order
	// is intentionally avoided so v5/v6/v7 comparisons are reproducible.
	var sampleName string
	for _, candidate := range []string{"blk.0.attn_gate.weight", "blk.0.ffn_gate.weight", "blk.0.attn_qkv.weight"} {
		if tensor, ok := g.Tensors[candidate]; ok && (tensor.Type == 8 || tensor.Type == 12) {
			sampleName = candidate
			break
		}
	}
	if sampleName == "" {
		t.Fatal("no deterministic Q4_K/Q8_0 projection found for kernel parity sample")
	}
	var sampleInput, samplePortable []float32
	portable.projectionObserver = func(name string, x []float32) {
		if name != sampleName || sampleInput != nil {
			return
		}
		sampleInput = append([]float32(nil), x...)
	}
	portable.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		err := portableQwenMatVec(g, name, x, dst)
		if err == nil && name == sampleName && samplePortable == nil {
			samplePortable = append([]float32(nil), dst...)
		}
		return true, err
	}
	var nativeLogits, portableLogits []float32
	for position, id := range ids[:steps] {
		nativeLogits, err = native.Forward(id, position)
		if err != nil {
			t.Fatalf("native forward at token %d: %v", position, err)
		}
		portableLogits, err = portable.Forward(id, position)
		if err != nil {
			t.Fatalf("portable forward at token %d: %v", position, err)
		}
		if position == 0 && sampleName != "" && samplePortable != nil {
			nativeSample, err := g.MatVec(sampleName, sampleInput, 0)
			if err != nil {
				t.Fatalf("native sample MatVec %s: %v", sampleName, err)
			}
			maxAbs, rmse, cosine, nativeTop1, portableTop1 := qwenLogitParity(nativeSample, samplePortable)
			tensor := g.Tensors[sampleName]
			t.Logf("QWEN38_NATIVE_VS_PORTABLE_KERNEL dll=%s tensor=%s type=%d max_abs=%g rmse=%g cosine=%.10f native_top1=%d portable_top1=%d top1_match=%t", version, sampleName, tensor.Type, maxAbs, rmse, cosine, nativeTop1, portableTop1, nativeTop1 == portableTop1)
			fp64Sample := make([]float32, len(samplePortable))
			if err := float64QwenMatVec(g, sampleName, sampleInput, fp64Sample); err != nil {
				t.Fatalf("float64 sample MatVec %s: %v", sampleName, err)
			}
			_, nativeRMSE64, _, _, _ := qwenLogitParity(nativeSample, fp64Sample)
			_, portableRMSE64, _, _, _ := qwenLogitParity(samplePortable, fp64Sample)
			t.Logf("QWEN38_NATIVE_VS_FP64_REFERENCE tensor=%s native_rmse=%g portable_rmse=%g", sampleName, nativeRMSE64, portableRMSE64)
		}
		maxAbs, rmse, cosine, nativeTop1, portableTop1 := qwenLogitParity(nativeLogits, portableLogits)
		recurrentDelta := qwenStateMaxAbs(native.recurrent, portable.recurrent)
		convDelta := qwenStateMaxAbs(native.convState, portable.convState)
		t.Logf("QWEN38_NATIVE_VS_PORTABLE dll=%s token=%d max_abs=%g rmse=%g cosine=%.10f native_top1=%d portable_top1=%d top1_match=%t recurrent_max_abs=%g conv_max_abs=%g", version, position, maxAbs, rmse, cosine, nativeTop1, portableTop1, nativeTop1 == portableTop1, recurrentDelta, convDelta)
	}
	if genSteps > 0 {
		nativeNext, portableNext := qwenGreedyToken(nativeLogits), qwenGreedyToken(portableLogits)
		matched := 0
		for generated := 0; generated < genSteps; generated++ {
			if nativeNext != portableNext {
				t.Logf("QWEN38_NATIVE_VS_PORTABLE_GREEDY_DIVERGENCE dll=%s generated_index=%d matched_prefix=%d native_token=%d portable_token=%d", version, generated, matched, nativeNext, portableNext)
				break
			}
			matched++
			if generated+1 == genSteps {
				break
			}
			nativeLogits, err = native.Forward(nativeNext, steps+generated)
			if err != nil {
				t.Fatalf("native greedy continuation at index %d: %v", generated, err)
			}
			portableLogits, err = portable.Forward(portableNext, steps+generated)
			if err != nil {
				t.Fatalf("portable greedy continuation at index %d: %v", generated, err)
			}
			nativeNext, portableNext = qwenGreedyToken(nativeLogits), qwenGreedyToken(portableLogits)
		}
		if matched == genSteps {
			t.Logf("QWEN38_NATIVE_VS_PORTABLE_GREEDY_MATCH dll=%s generated_tokens=%d", version, matched)
		}
	}
}

// TestQwen38Q4KQ15CandidateGreedyParity routes only Q4_K projections through
// the isolated ABI v8 Q15 kernel. All other tensor types remain on production
// v7, and a third model uses the scalar portable FP32 reference throughout.
func TestQwen38Q4KQ15CandidateGreedyParity(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_Q4K_Q15_PARITY") != "1" {
		t.Skip("set LOCALAI_QWEN38_Q4K_Q15_PARITY=1 to test the isolated Q4_K Q15 candidate")
	}
	if nativequant.NativeDLLVersion() != "v7" {
		t.Fatalf("production baseline must be native v7, got %q", nativequant.NativeDLLVersion())
	}
	if err := lowbitnative.Status(); err != nil {
		t.Fatalf("explicit ABI v8 candidate unavailable: %v", err)
	}
	if lowbitnative.ABIVersion() != 8 {
		t.Fatalf("candidate ABI=%d, want 8", lowbitnative.ABIVersion())
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF is required")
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
	promptText := "Explain how a computer processor executes instructions, using clear steps and a short example."
	promptRepeats := 1
	if raw := os.Getenv("LOCALAI_QWEN38_Q4K_Q15_PROMPT_REPEATS"); raw != "" {
		promptRepeats, err = strconv.Atoi(raw)
		if err != nil || promptRepeats < 1 || promptRepeats > 32 {
			t.Fatalf("invalid LOCALAI_QWEN38_Q4K_Q15_PROMPT_REPEATS %q (want 1..32)", raw)
		}
	}
	ids, err := tok.Encode(strings.TrimSpace(strings.Repeat(promptText+" ", promptRepeats)), nil)
	if err != nil || len(ids) == 0 {
		t.Fatalf("encode fixed Qwen3.8 prompt: tokens=%d err=%v", len(ids), err)
	}
	steps, genSteps := 8, 8
	if raw := os.Getenv("LOCALAI_QWEN38_Q4K_Q15_STEPS"); raw != "" {
		steps, err = strconv.Atoi(raw)
		if err != nil || steps < 1 {
			t.Fatalf("invalid LOCALAI_QWEN38_Q4K_Q15_STEPS %q", raw)
		}
	}
	if raw := os.Getenv("LOCALAI_QWEN38_Q4K_Q15_GENERATE_STEPS"); raw != "" {
		genSteps, err = strconv.Atoi(raw)
		if err != nil || genSteps < 0 {
			t.Fatalf("invalid LOCALAI_QWEN38_Q4K_Q15_GENERATE_STEPS %q", raw)
		}
	}
	steps = min(steps, len(ids))
	q15Threads := nativequant.NativeWorkers(0)
	if raw := os.Getenv("LOCALAI_QWEN38_Q4K_Q15_THREADS"); raw != "" {
		q15Threads, err = strconv.Atoi(raw)
		if err != nil || q15Threads < 1 {
			t.Fatalf("invalid LOCALAI_QWEN38_Q4K_Q15_THREADS %q", raw)
		}
	}
	t.Logf("QWEN38_Q4K_Q15_TEST_CONFIG prompt_tokens_available=%d prompt_tokens_used=%d prompt_repeats=%d generated_tokens=%d q15_threads=%d v7_threads=%d", len(ids), steps, promptRepeats, genSteps, q15Threads, nativequant.NativeWorkers(0))
	maxSeq := max(16, steps+genSteps+1)
	native, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	q15, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	portable, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	q4kCount := 0
	for _, tensor := range g.Tensors {
		if tensor.Type == 12 && len(tensor.Shape) == 2 {
			q4kCount++
		}
	}
	if q4kCount == 0 {
		t.Fatal("target GGUF contains no Q4_K matrices")
	}
	rawCache := make(map[string][]byte, q4kCount)
	q15.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		tensor, ok := g.Tensors[name]
		if !ok || tensor.Type != 12 {
			return false, nil
		}
		raw := rawCache[name]
		if raw == nil {
			var readErr error
			raw, readErr = g.TensorData(name)
			if readErr != nil {
				return true, readErr
			}
			rawCache[name] = raw
		}
		if callErr := lowbitnative.MatVecQ4KQ15Into(raw, int(tensor.Shape[0]), int(tensor.Shape[1]), x, q15Threads, dst); callErr != nil {
			return true, fmt.Errorf("Q4_K Q15 %s: %w", name, callErr)
		}
		return true, nil
	}
	portable.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		return true, portableQwenMatVec(g, name, x, dst)
	}

	var nativeLogits, q15Logits, portableLogits []float32
	var v7ForwardTime, q15ForwardTime, portableForwardTime time.Duration
	for position, id := range ids[:steps] {
		started := time.Now()
		nativeLogits, err = native.Forward(id, position)
		v7ForwardTime += time.Since(started)
		if err != nil {
			t.Fatalf("v7 forward token %d: %v", position, err)
		}
		started = time.Now()
		q15Logits, err = q15.Forward(id, position)
		q15ForwardTime += time.Since(started)
		if err != nil {
			t.Fatalf("Q4_K Q15 forward token %d: %v", position, err)
		}
		started = time.Now()
		portableLogits, err = portable.Forward(id, position)
		portableForwardTime += time.Since(started)
		if err != nil {
			t.Fatalf("portable FP32 forward token %d: %v", position, err)
		}
		v7Max, v7RMSE, v7Cos, v7Top, portableTop := qwenLogitParity(nativeLogits, portableLogits)
		q15Max, q15RMSE, q15Cos, q15Top, _ := qwenLogitParity(q15Logits, portableLogits)
		t.Logf("QWEN38_Q4K_Q15_PROMPT token=%d q4k_matrices=%d v7_max_abs=%g v7_rmse=%g v7_cosine=%.10f v7_top1=%d q15_max_abs=%g q15_rmse=%g q15_cosine=%.10f q15_top1=%d portable_top1=%d v7_top1_match=%t q15_top1_match=%t recurrent_v7=%g recurrent_q15=%g conv_v7=%g conv_q15=%g", position, q4kCount, v7Max, v7RMSE, v7Cos, v7Top, q15Max, q15RMSE, q15Cos, q15Top, portableTop, v7Top == portableTop, q15Top == portableTop, qwenStateMaxAbs(native.recurrent, portable.recurrent), qwenStateMaxAbs(q15.recurrent, portable.recurrent), qwenStateMaxAbs(native.convState, portable.convState), qwenStateMaxAbs(q15.convState, portable.convState))
	}
	if genSteps == 0 {
		return
	}
	nativeNext := qwenGreedyToken(nativeLogits)
	q15Next := qwenGreedyToken(q15Logits)
	portableNext := qwenGreedyToken(portableLogits)
	v7Matched, q15Matched := 0, 0
	v7Diverged, q15Diverged := false, false
	for generated := 0; generated < genSteps; generated++ {
		if !v7Diverged && nativeNext == portableNext {
			v7Matched++
		} else if !v7Diverged {
			v7Diverged = true
			t.Logf("QWEN38_V7_VS_PORTABLE_GREEDY_DIVERGENCE generated_index=%d native_token=%d portable_token=%d", generated, nativeNext, portableNext)
		}
		if !q15Diverged && q15Next == portableNext {
			q15Matched++
		} else if !q15Diverged {
			q15Diverged = true
			t.Logf("QWEN38_Q4K_Q15_VS_PORTABLE_GREEDY_DIVERGENCE generated_index=%d q15_token=%d portable_token=%d", generated, q15Next, portableNext)
		}
		if generated+1 == genSteps {
			break
		}
		started := time.Now()
		nativeLogits, err = native.Forward(nativeNext, steps+generated)
		v7ForwardTime += time.Since(started)
		if err != nil {
			t.Fatalf("v7 continuation %d: %v", generated, err)
		}
		started = time.Now()
		q15Logits, err = q15.Forward(q15Next, steps+generated)
		q15ForwardTime += time.Since(started)
		if err != nil {
			t.Fatalf("Q4_K Q15 continuation %d: %v", generated, err)
		}
		started = time.Now()
		portableLogits, err = portable.Forward(portableNext, steps+generated)
		portableForwardTime += time.Since(started)
		if err != nil {
			t.Fatalf("portable continuation %d: %v", generated, err)
		}
		nativeNext = qwenGreedyToken(nativeLogits)
		q15Next = qwenGreedyToken(q15Logits)
		portableNext = qwenGreedyToken(portableLogits)
	}
	t.Logf("QWEN38_Q4K_Q15_GREEDY_SUMMARY prompt_tokens=%d generated_tokens=%d v7_matched_prefix=%d q15_matched_prefix=%d v7_forward_ms=%.3f q15_forward_ms=%.3f portable_forward_ms=%.3f", steps, genSteps, v7Matched, q15Matched, float64(v7ForwardTime)/1e6, float64(q15ForwardTime)/1e6, float64(portableForwardTime)/1e6)
}
