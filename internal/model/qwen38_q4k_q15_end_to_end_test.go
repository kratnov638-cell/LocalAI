package model

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"testing"

	"localai/internal/experimental/lowbitnative"
	"localai/internal/gguf"
	"localai/internal/nativequant"
	"localai/internal/tokenizer"
)

// TestQwen38Q4KQ15EndToEnd validates the isolated ABI-v8 Q4_K Q15 kernel in a
// complete Qwen3.8 decode. Only Q4_K projections use the candidate; Q6_K and
// all other types stay on the ordinary v7 path. The comparison model uses the
// portable dequantize+FP32-dot implementation for every matrix.
func TestQwen38Q4KQ15EndToEnd(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_Q4K_Q15_E2E") != "1" {
		t.Skip("set LOCALAI_QWEN38_Q4K_Q15_E2E=1 to run the isolated Q4_K Q15 end-to-end test")
	}
	if version := nativequant.NativeDLLVersion(); version != "v7" {
		t.Fatalf("production baseline must be native v7, got %q", version)
	}
	if err := lowbitnative.Status(); err != nil {
		t.Fatal(err)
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
	if arch, _ := g.Metadata["general.architecture"].(string); arch != "qwen35" {
		t.Fatalf("expected Qwen3.8 GGUF architecture qwen35, got %q", arch)
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode("Explain how a computer processor executes instructions, using clear steps and a short example.", nil)
	if err != nil || len(ids) == 0 {
		t.Fatalf("encode fixed prompt: tokens=%d err=%v", len(ids), err)
	}
	steps := len(ids)
	if raw := os.Getenv("LOCALAI_QWEN38_Q4K_Q15_PROMPT_STEPS"); raw != "" {
		steps, err = strconv.Atoi(raw)
		if err != nil || steps < 1 {
			t.Fatalf("invalid LOCALAI_QWEN38_Q4K_Q15_PROMPT_STEPS %q", raw)
		}
	}
	steps = min(steps, len(ids))
	genSteps := 8
	if raw := os.Getenv("LOCALAI_QWEN38_Q4K_Q15_GENERATE_STEPS"); raw != "" {
		genSteps, err = strconv.Atoi(raw)
		if err != nil || genSteps < 0 {
			t.Fatalf("invalid LOCALAI_QWEN38_Q4K_Q15_GENERATE_STEPS %q", raw)
		}
	}
	maxSeq := max(16, steps+genSteps+1)
	portable, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	candidate, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	portable.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		return true, portableQwenMatVec(g, name, x, dst)
	}
	candidateThreads := max(1, runtime.GOMAXPROCS(0))
	usedQ4K := false
	candidate.projectionOverride = func(name string, x, dst []float32) (bool, error) {
		tensor, ok := g.Tensors[name]
		if !ok || tensor.Type != 12 { // GGML_TYPE_Q4_K
			return false, nil
		}
		if len(tensor.Shape) != 2 {
			return true, fmt.Errorf("%s: Q4_K projection is not a matrix", name)
		}
		usedQ4K = true
		raw, err := g.TensorData(name)
		if err != nil {
			return true, err
		}
		if err := lowbitnative.MatVecQ4KQ15Into(raw, int(tensor.Shape[0]), int(tensor.Shape[1]), x, candidateThreads, dst); err != nil {
			return true, fmt.Errorf("Q4_K Q15 candidate %s: %w", name, err)
		}
		return true, nil
	}
	var candidateLogits, portableLogits []float32
	for position, id := range ids[:steps] {
		candidateLogits, err = candidate.Forward(id, position)
		if err != nil {
			t.Fatalf("Q4_K Q15 candidate forward token %d: %v", position, err)
		}
		portableLogits, err = portable.Forward(id, position)
		if err != nil {
			t.Fatalf("portable reference forward token %d: %v", position, err)
		}
		maxAbs, rmse, cosine, candidateTop1, portableTop1 := qwenLogitParity(candidateLogits, portableLogits)
		recurrentDelta := qwenStateMaxAbs(candidate.recurrent, portable.recurrent)
		convDelta := qwenStateMaxAbs(candidate.convState, portable.convState)
		t.Logf("QWEN38_Q4K_Q15_E2E token=%d max_abs=%g rmse=%g cosine=%.10f candidate_top1=%d portable_top1=%d top1_match=%t recurrent_max_abs=%g conv_max_abs=%g", position, maxAbs, rmse, cosine, candidateTop1, portableTop1, candidateTop1 == portableTop1, recurrentDelta, convDelta)
	}
	if !usedQ4K {
		t.Fatal("the candidate model did not execute any Q4_K projection")
	}
	if genSteps == 0 {
		return
	}
	candidateNext, portableNext := qwenGreedyToken(candidateLogits), qwenGreedyToken(portableLogits)
	matched := 0
	for generated := 0; generated < genSteps; generated++ {
		if candidateNext != portableNext {
			t.Fatalf("Q4_K Q15 greedy divergence at generated index %d after %d matching tokens: candidate=%d portable=%d", generated, matched, candidateNext, portableNext)
		}
		matched++
		if generated+1 == genSteps {
			break
		}
		candidateLogits, err = candidate.Forward(candidateNext, steps+generated)
		if err != nil {
			t.Fatalf("Q4_K Q15 greedy continuation %d: %v", generated, err)
		}
		portableLogits, err = portable.Forward(portableNext, steps+generated)
		if err != nil {
			t.Fatalf("portable greedy continuation %d: %v", generated, err)
		}
		candidateNext, portableNext = qwenGreedyToken(candidateLogits), qwenGreedyToken(portableLogits)
	}
	t.Logf("QWEN38_Q4K_Q15_GREEDY_MATCH generated_tokens=%d", matched)
}
