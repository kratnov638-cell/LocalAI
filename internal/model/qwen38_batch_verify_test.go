package model

import (
	"context"
	"fmt"
	"os"
	"testing"
	"time"

	"localai/internal/gguf"
	"localai/internal/tokenizer"
)

func qwen38CloneRuntimeState(src, dst *Qwen35) {
	dst.recurrent = make(map[int][]float32, len(src.recurrent))
	for layer, state := range src.recurrent {
		dst.recurrent[layer] = append([]float32(nil), state...)
	}
	dst.convState = make(map[int][]float32, len(src.convState))
	for layer, state := range src.convState {
		dst.convState[layer] = append([]float32(nil), state...)
	}
	dst.kCache = make(map[int][]float32, len(src.kCache))
	for layer, cache := range src.kCache {
		dst.kCache[layer] = append([]float32(nil), cache...)
	}
	dst.vCache = make(map[int][]float32, len(src.vCache))
	for layer, cache := range src.vCache {
		dst.vCache[layer] = append([]float32(nil), cache...)
	}
}

func qwen38AssertRuntimeStateMapEqual(t *testing.T, name string, want, got map[int][]float32) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s state layer count=%d want=%d", name, len(got), len(want))
	}
	for layer, wantValues := range want {
		gotValues, ok := got[layer]
		if !ok {
			t.Fatalf("%s state is missing layer %d", name, layer)
		}
		assertFloat32BitsEqual(t, fmt.Sprintf("%s state layer %d", name, layer), wantValues, gotValues)
	}
}

// TestQwen38BatchVerifyContinuation compares a batched continuation against
// the unchanged token-at-a-time target path after a populated prompt cache.
// It is a feasibility probe for MTP verification, not production decoding.
func TestQwen38BatchVerifyContinuation(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_BATCH_VERIFY") != "1" {
		t.Skip("set LOCALAI_QWEN38_BATCH_VERIFY=1 to probe batched continuation verification")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name a Qwen3.8 GGUF")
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
	prompt, err := tok.Encode("Modern processors execute programs by repeatedly fetching instructions from memory, decoding their operations, and dispatching work to execution units. The control unit coordinates the pipeline, while arithmetic logic units perform integer operations and floating point units handle numerical calculations. Small caches reduce memory latency, branch prediction avoids pipeline stalls, and out-of-order execution keeps available units busy.", nil)
	if err != nil || len(prompt) < 16 {
		t.Fatalf("batch verify prompt tokens=%d err=%v", len(prompt), err)
	}
	const draftCount = 4
	maxSeq := len(prompt) + draftCount + 2
	base, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	outputNorm, err := base.weight("output_norm.weight")
	if err != nil {
		t.Fatal(err)
	}
	trunkHiddenStates := make([][]float32, len(prompt))
	var trunkLogits []float32
	for position, token := range prompt {
		logits, trace, forwardErr := base.ForwardTrace(token, position)
		if forwardErr != nil {
			t.Fatalf("prompt prefill position=%d: %v", position, forwardErr)
		}
		trunkLogits = logits
		if err := base.normInto(trace[len(trace)-1], outputNorm, base.normScratch); err != nil {
			t.Fatal(err)
		}
		trunkHiddenStates[position] = append([]float32(nil), base.normScratch...)
	}
	if _, ok := g.Tensors["blk.32.nextn.eh_proj.weight"]; !ok {
		t.Skip("model has no MTP block; use a Qwen3.8 Q4/Q8 export")
	}
	if err := qwen38MTPPrimeCache(base, prompt, trunkHiddenStates); err != nil {
		t.Fatalf("prime MTP cache: %v", err)
	}
	drafts := make([]int, 0, draftCount)
	currentToken := qwen38Argmax(trunkLogits)
	currentHidden := trunkHiddenStates[len(prompt)-1]
	for step := 0; step < draftCount; step++ {
		logits, nextHidden, draftErr := qwen38MTPForwardStep(base, currentToken, currentHidden, len(prompt)-1+step, false, false)
		if draftErr != nil {
			t.Fatalf("MTP draft step=%d: %v", step, draftErr)
		}
		draft := qwen38Argmax(logits)
		drafts = append(drafts, draft)
		currentToken, currentHidden = draft, nextHidden
	}
	seq, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	batch, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	qwen38CloneRuntimeState(base, seq)
	qwen38CloneRuntimeState(base, batch)
	startPos := len(prompt)
	seqLogits := make([][]float32, len(drafts))
	seqStart := time.Now()
	for i, token := range drafts {
		logits, forwardErr := seq.Forward(token, startPos+i)
		if forwardErr != nil {
			t.Fatalf("sequential target step=%d: %v", i, forwardErr)
		}
		seqLogits[i] = logits
	}
	seqTime := time.Since(seqStart)
	batchStart := time.Now()
	batchLogits, err := batch.forwardSequenceLogitsAt(drafts, startPos, context.Background())
	batchTime := time.Since(batchStart)
	if err != nil {
		t.Fatalf("batch target verification: %v", err)
	}
	if len(batchLogits) != len(seqLogits) {
		t.Fatalf("batch logits rows=%d want=%d", len(batchLogits), len(seqLogits))
	}
	mismatches := 0
	for i := range seqLogits {
		assertFloat32BitsEqual(t, fmt.Sprintf("Qwen3.8 batch verification logits row %d", i), seqLogits[i], batchLogits[i])
		seqTop, batchTop := qwen38Argmax(seqLogits[i]), qwen38Argmax(batchLogits[i])
		metrics := qwen35LowbitCompare(seqLogits[i], batchLogits[i])
		if seqTop != batchTop {
			mismatches++
		}
		t.Logf("QWEN38_BATCH_VERIFY target=%q row=%d draft_token=%d sequential_top1=%d batch_top1=%d top1_match=%t cosine=%.8f rmse=%.8g", path, i, drafts[i], seqTop, batchTop, seqTop == batchTop, metrics.Cosine, metrics.RMSE)
	}
	qwen38AssertRuntimeStateMapEqual(t, "recurrent", seq.recurrent, batch.recurrent)
	qwen38AssertRuntimeStateMapEqual(t, "convolution", seq.convState, batch.convState)
	qwen38AssertRuntimeStateMapEqual(t, "K cache", seq.kCache, batch.kCache)
	qwen38AssertRuntimeStateMapEqual(t, "V cache", seq.vCache, batch.vCache)
	t.Logf("QWEN38_BATCH_VERIFY_SUMMARY target=%q drafts=%v sequential_ms=%.3f batch_ms=%.3f speedup=%.3fx top1_mismatches=%d recurrent_state_exact=true conv_state_exact=true kv_cache_exact=true", path, drafts, float64(seqTime.Microseconds())/1000, float64(batchTime.Microseconds())/1000, float64(seqTime)/float64(batchTime), mismatches)
	if mismatches != 0 {
		t.Errorf("batch verifier changed %d/%d greedy target tokens", mismatches, len(drafts))
	}
}
